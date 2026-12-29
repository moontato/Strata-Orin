// strata/program/orin_shared_vision.hpp - the Orin shared serving route's picture plan (host-only).
//
// A picture reaches this route as three things: its embedding rows (the strata-vision record the harness wrote in
// the pinned vision directory), its grid (nx columns, ny rows), and the run of <|image_pad|> tokens that holds its
// cells in the prompt.  Everything here is host arithmetic the shared adapters can be tested against; nothing here
// touches CUDA, and nothing here decides whether the model is correct - it decides what the native path must be
// given, and what it must refuse.
//
// The layout is the one the engine's GENI path already uses for the same model (and `vision_mrope_positions_qwen`
// in strata/ling32/ling32_vision.hpp states as a rule): a picture of ny rows x nx columns starting at rotary
// position p puts its cell (y, x) at t = p, h = p + y, w = p + x, and the text after the picture continues at
// p + max(nx, ny), not at p + nx*ny.  So a prompt's cells and its rotary positions are two different things:
//   - the logical KV cell index (which page holds the cell, which cell the next token writes) is the cell index,
//     and it counts every pad token;
//   - the rotary position a rope kernel rotates by comes from this plan's (t, h, w) table.
// A picture therefore shortens the rotary span without shortening the prompt: `delta` is that difference, and it
// is what every cell after the last picture must be rotated by, in the prompt path and in every later decode step.
//
// Per owner: each owner gets its own plan, and its own copy of that plan in the shared device table.  Two owners
// with different pictures have different tables; the adapters keep the device table's contents matched to the
// owner whose work is being dispatched (see orin_shared_serve_cuda.hpp / orin_shared_mtp_cuda.hpp).  A text-only
// owner has no plan, and the identity table it needs is the same one the text-only lane has always had.
//
// Checkpointing: identical placeholder token ids and identical grid dimensions can hold different pictures, so a
// checkpoint that covers picture cells is reusable only against the same picture content.  `image_key` is that
// content's identity, built the way the conversation cache builds it (#2228): the picture's row count and grid,
// then its embedding bytes.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace strata::program::orin_shared_vision {

/// qwen4exp.ple.image_token_id: <|image_pad|>.  The PLE hash reads it for image cells, and a prompt's picture
/// cells are exactly a run of it.
inline constexpr int64_t kImagePadToken = 248056;
/// int32 'SVE1': a strata-vision embedding record (magic, rows, nx, ny, n_embd, then rows x n_embd floats).
inline constexpr uint32_t kRecordMagic = 0x31455653u;
/// One owner's bounded picture set, and the bounds of one picture.  A request that needs more than this is
/// refused rather than silently truncated.
inline constexpr uint32_t kMaxImagesPerOwner = 8;
inline constexpr uint32_t kMaxImageColumns = 4096;
inline constexpr uint32_t kMaxImageRows = 4096;
inline constexpr uint32_t kMaxImageCells = 16384;      // one picture's merged rows (nx * ny)
inline constexpr size_t kMaxImageBytes = 256ull << 20; // one picture's embedding bytes
inline constexpr size_t kMaxOwnerImageBytes = 1024ull << 20;
/// The harness names a picture by its 16-hex id; the engine only ever opens <pinned dir>/<id>.sve.
inline constexpr size_t kImageIdLength = 16;
// The model's rotary range: a cell at or past this has no rotary row, which is how the engine marks a position
// the rope table does not cover.  A picture plan is refused rather than let a cell fall off the end of it.
inline constexpr int64_t kRotaryCells = 0xFFF0LL;

inline uint64_t fnv1a(const void* data, size_t bytes, uint64_t seed = 1469598103934665603ull) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint64_t h = seed;
    for (size_t i = 0; i < bytes; ++i) {
        h ^= uint64_t(p[i]);
        h *= 1099511628211ull;
    }
    return h;
}

inline bool image_id_ok(std::string_view id) {
    if (id.size() != kImageIdLength) return false;
    for (char c : id) {
        const bool hex = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        if (!hex) return false;
    }
    return true;
}

/// One picture the harness named on the wire: `<id>:<nx>:<ny>`, pictures separated by ';'.
struct ImageSource {
    std::string id;
    uint32_t nx = 0;   // columns
    uint32_t ny = 0;   // rows
};

inline bool parse_image_clause(std::string_view text, std::vector<ImageSource>& out) {
    out.clear();
    if (text.empty() || text.front() == ';' || text.back() == ';') return false;
    while (!text.empty()) {
        const size_t at = text.find(';');
        const std::string_view item = at == std::string_view::npos ? text : text.substr(0, at);
        std::string_view id, nx_text, ny_text;
        {
            const size_t first = item.find(':');
            if (first == std::string_view::npos) return false;
            id = item.substr(0, first);
            const std::string_view rest = item.substr(first + 1);
            const size_t second = rest.find(':');
            if (second == std::string_view::npos) return false;
            nx_text = rest.substr(0, second);
            ny_text = rest.substr(second + 1);
            if (ny_text.find(':') != std::string_view::npos) return false;
        }
        if (!image_id_ok(id) || nx_text.empty() || ny_text.empty()) return false;
        auto decimal = [](std::string_view text, uint32_t high, uint32_t& value) {
            if (text.size() > 10 || (text.size() > 1 && text.front() == '0')) return false;
            uint64_t parsed = 0;
            for (char c : text) {
                if (c < '0' || c > '9') return false;
                parsed = parsed * 10ull + uint64_t(c - '0');
                if (parsed > high) return false;
            }
            if (parsed == 0) return false;
            value = (uint32_t) parsed;
            return true;
        };
        ImageSource source;
        source.id.assign(id);
        if (!decimal(nx_text, kMaxImageColumns, source.nx) || !decimal(ny_text, kMaxImageRows, source.ny)) return false;
        if (uint64_t(source.nx) * source.ny > kMaxImageCells) return false;
        out.push_back(std::move(source));
        if (at == std::string_view::npos) break;
        text.remove_prefix(at + 1);
        if (out.size() > kMaxImagesPerOwner) return false;
    }
    return !out.empty() && out.size() <= kMaxImagesPerOwner;
}

/// One record read from a pinned vision file, with where its floats live in the caller's buffer.
struct ImageRecord {
    uint32_t rows = 0;   // nx * ny merged rows
    uint32_t nx = 0;
    uint32_t ny = 0;
    uint32_t width = 0;  // n_embd
    size_t offset = 0;   // index into the float buffer
    size_t file_at = 0;  // where this record's rows sit in the file it was read from

    const float* begin(const std::vector<float>& embeddings) const {
        return embeddings.data() + offset;
    }
    size_t bytes() const { return size_t(rows) * size_t(width) * sizeof(float); }
};

/// Read strata-vision records from an in-memory image of the file.  Every field is bounded against the model's
/// embedding width and against the per-picture and per-owner byte caps; a file that does not parse whole records,
/// or whose grid does not match its row count, is refused.
inline bool read_records(const std::vector<uint8_t>& file, uint32_t n_embd, std::vector<ImageRecord>& out,
                         std::string& err) {
    out.clear();
    err.clear();
    if (n_embd == 0) {
        err = "the model's embedding width is unknown";
        return false;
    }
    constexpr size_t header_bytes = 5 * sizeof(int32_t);
    size_t at = 0, total = 0;
    while (at < file.size()) {
        if (file.size() - at < header_bytes) {
            err = "the embeddings file ends inside a record header";
            return false;
        }
        int32_t header[5];
        std::memcpy(header, file.data() + at, header_bytes);
        at += header_bytes;
        if ((uint32_t) header[0] != kRecordMagic) {
            err = "the embeddings file is not strata-vision records";
            return false;
        }
        ImageRecord record;
        record.rows = (uint32_t) header[1];
        record.nx = (uint32_t) header[2];
        record.ny = (uint32_t) header[3];
        record.width = (uint32_t) header[4];
        if (header[1] < 1 || header[2] < 1 || header[3] < 1 || uint64_t(record.nx) * record.ny != record.rows ||
            record.rows > kMaxImageCells || record.nx > kMaxImageColumns || record.ny > kMaxImageRows) {
            err = "a picture's grid does not match its row count";
            return false;
        }
        if (record.width != n_embd) {
            err = "the embeddings file is " + std::to_string(record.width) + " wide, the model is " +
                  std::to_string(n_embd);
            return false;
        }
        if (record.bytes() > kMaxImageBytes) {
            err = "one picture is larger than the per-picture bound";
            return false;
        }
        if (file.size() - at < record.bytes()) {
            err = "the embeddings file ends inside a picture";
            return false;
        }
        record.offset = total;
        record.file_at = at;   // where this record's rows sit in the file the caller read
        total += record.rows * record.width;
        if (total > kMaxOwnerImageBytes / sizeof(float) || out.size() >= kMaxImagesPerOwner) {
            err = "the embeddings file is larger than the owner bound";
            return false;
        }
        at += record.bytes();
        out.push_back(record);
    }
    if (out.empty()) {
        err = "the embeddings file holds no picture";
        return false;
    }
    return true;
}

/// Copy one record's rows out of the file image and onto the end of the caller's float buffer.  The offsets
/// read_records gave the records line up with the buffer built in the same order.
inline bool append_record_rows(const std::vector<uint8_t>& file, const ImageRecord& record, std::vector<float>& out) {
    if (record.file_at + record.bytes() > file.size()) return false;
    const size_t at = out.size();
    out.resize(at + record.rows * record.width);
    std::memcpy(out.data() + at, file.data() + record.file_at, record.bytes());
    return true;
}

/// What the conversation cache compares for one picture: its grid and its embedding bytes (#2228).
inline uint64_t image_key(const ImageRecord& record, const std::vector<float>& embeddings) {
    const int64_t grid[3] = {(int64_t) record.rows, (int64_t) record.nx, (int64_t) record.ny};
    uint64_t h = fnv1a(grid, sizeof grid);
    return fnv1a(record.begin(embeddings), record.bytes(), h);
}

/// The prompt cells one picture occupies (half-open, logical KV cells).
struct CellSpan {
    uint32_t begin = 0;
    uint32_t end = 0;
    bool operator==(const CellSpan& other) const { return begin == other.begin && end == other.end; }
};

/// One owner's picture plan: the cells each picture holds, each picture's content key, the (t, h, w) mapping of
/// every cell from 0 to range_end, and the rotary shift every cell from range_end on must be rotated by.
///
/// The table starts at cell 0 on purpose.  Two owners share one device table, so a switch has to leave no cell
/// holding the other owner's mapping: the owner that takes the table writes its own mapping over every cell it
/// can reach, text cells included.
struct Plan {
    std::vector<uint64_t> keys;       // per picture, prompt order
    std::vector<uint32_t> nx, ny;     // per picture
    std::vector<CellSpan> spans;      // per picture
    std::vector<int32_t> table;       // (t, h, w) for every cell in [0, range_end)
    uint32_t range_end = 0;           // exclusive
    int64_t delta = 0;                // cells at or past the prompt rotate by cell + delta
    std::vector<const float*> rows;   // per prompt cell: the picture row to embed, or null for the token itself
    size_t embedding_bytes = 0;

    bool active() const { return !spans.empty(); }
    /// Every cell this plan describes, in logical order: the pictures and the text between and after them.
    uint32_t prompt_cells() const { return (uint32_t) rows.size(); }
    int32_t rotary(uint32_t cell, uint32_t axis) const {
        if (cell < range_end) return table[(size_t) cell * 3 + axis];
        return (int32_t) ((int64_t) cell + delta);   // past the prompt: the shifted identity
    }

    /// Cells past the prompt (what a decode step writes) rotate by cell + delta.  Growing the table keeps the
    /// written range exactly as wide as the cells this owner has reached.
    bool extend_to(uint32_t cells, uint32_t limit) {
        if (!active() || cells > limit || cells < range_end) return false;
        table.reserve(table.size() + size_t(cells - range_end) * 3);
        for (uint32_t c = range_end; c < cells; ++c) {
            const int32_t value = (int32_t) ((int64_t) c + delta);
            table.push_back(value);
            table.push_back(value);
            table.push_back(value);
        }
        range_end = cells;
        return true;
    }
};

/// Build one owner's plan.  The prompt's pad runs and the records must agree one for one, in order; a run that is
/// not the picture's whole cell count, a prompt that ends in a picture, a rotary position outside the model's
/// rotary range, or a picture whose cells fall outside the owner's cell bound is refused with a name.
inline bool build_plan(const std::vector<int64_t>& prompt, const std::vector<ImageSource>& sources,
                       const std::vector<ImageRecord>& records, const std::vector<float>& embeddings,
                       uint32_t n_embd, uint32_t cell_limit, int64_t rotary_limit, Plan& out, std::string& err) {
    out = {};
    err.clear();
    const uint64_t n = prompt.size();
    if (n == 0 || n > cell_limit) {
        err = "the prompt does not fit the owner's cells";
        return false;
    }
    if (sources.size() != records.size()) {
        err = "the request names " + std::to_string(sources.size()) + " pictures and the file holds " +
              std::to_string(records.size());
        return false;
    }
    for (const auto& record : records)
        if (record.width != n_embd) {
            err = "the embeddings file is not the model's width";
            return false;
        }
    out.keys.reserve(sources.size());
    out.nx.reserve(sources.size());
    out.ny.reserve(sources.size());
    out.spans.reserve(sources.size());
    out.rows.assign((size_t) n, nullptr);

    auto put = [&](int64_t t, int64_t h, int64_t w) {
        out.table.push_back((int32_t) t);
        out.table.push_back((int32_t) h);
        out.table.push_back((int32_t) w);
    };
    uint64_t cell = 0, index = 0;
    int64_t rotary = 0;
    out.table.reserve((size_t) n * 3);
    while (cell < n) {
        if (prompt[(size_t) cell] != kImagePadToken) {
            if (rotary > rotary_limit) {
                err = "a text cell's rotary position is outside the model's rotary range";
                return false;
            }
            put(rotary, rotary, rotary);
            ++rotary;
            ++cell;
            continue;
        }
        if (index >= records.size()) {
            err = "the prompt has more picture cells than the request names pictures";
            return false;
        }
        const ImageRecord& record = records[index];
        const ImageSource& source = sources[index];
        if (source.nx != record.nx || source.ny != record.ny) {
            err = "picture " + std::to_string(index + 1) + ": the request says " + std::to_string(source.nx) + "x" +
                  std::to_string(source.ny) + " and the embeddings hold " + std::to_string(record.nx) + "x" +
                  std::to_string(record.ny);
            return false;
        }
        uint64_t run = 0;
        while (cell + run < n && prompt[(size_t) (cell + run)] == kImagePadToken) ++run;
        if (run != record.rows) {
            err = "picture " + std::to_string(index + 1) + ": the prompt has " + std::to_string(run) +
                  " <|image_pad|> cells and the picture needs " + std::to_string(record.rows);
            return false;
        }
        if (cell + run > cell_limit) {
            err = "a picture's cells fall outside the owner's cells";
            return false;
        }
        for (uint64_t j = 0; j < run; ++j) {
            const int64_t y = (int64_t) (j / record.nx), x = (int64_t) (j % record.nx);
            if (rotary + std::max(y, x) > rotary_limit) {
                err = "a picture's rotary position is outside the model's rotary range";
                return false;
            }
            put((int64_t) rotary, (int64_t) (rotary + y), (int64_t) (rotary + x));
            out.rows[(size_t) (cell + j)] = embeddings.data() + record.offset + (size_t) j * record.width;
        }
        out.keys.push_back(image_key(record, embeddings));
        out.nx.push_back(record.nx);
        out.ny.push_back(record.ny);
        out.spans.push_back(CellSpan{(uint32_t) cell, (uint32_t) (cell + run)});
        out.embedding_bytes += record.bytes();
        cell += run;
        rotary += (int64_t) std::max((uint64_t) record.nx, (uint64_t) record.ny);
        ++index;
    }
    if (index != records.size()) {
        err = "the request names " + std::to_string(records.size()) + " pictures and the prompt holds " +
              std::to_string(index);
        return false;
    }
    if (n > 0 && prompt[(size_t) (n - 1)] == kImagePadToken) {
        err = "a prompt cannot end in a picture";
        return false;
    }
    out.delta = (int64_t) rotary - (int64_t) n;
    if (out.delta > 0) {
        err = "the picture layout moved rotary positions forward past the prompt";
        return false;   // max(nx, ny) <= nx*ny for every picture this route accepts
    }
    out.range_end = (uint32_t) n;
    return true;
}

/// The pictures a checkpoint at `cells` covers, as the keys the next request must present.  A checkpoint may not
/// sit inside one picture: a record whose cells end past the checkpoint cannot be compared cell by cell.
/// Which pictures a checkpoint at `cells` was taken over, in prompt order.  A boundary that falls inside a picture
/// is refused outright: half a picture's cells cannot be compared with, or restored as, that picture.
inline bool pictures_under_checkpoint(const std::vector<uint64_t>& keys, const std::vector<CellSpan>& spans,
                                      uint32_t cells, std::vector<uint64_t>& covered, bool& splits_a_picture) {
    covered.clear();
    splits_a_picture = false;
    for (size_t i = 0; i < spans.size(); ++i) {
        const CellSpan& span = spans[i];
        if (span.begin >= cells) break;
        if (span.end > cells) {
            splits_a_picture = true;
            return false;
        }
        covered.push_back(keys[i]);
    }
    return true;
}

inline bool pictures_under_checkpoint(const Plan& plan, uint32_t cells, std::vector<uint64_t>& covered,
                                      bool& splits_a_picture) {
    return pictures_under_checkpoint(plan.keys, plan.spans, cells, covered, splits_a_picture);
}

/// Compare a request's pictures against the ones a checkpoint was taken over.  Equal count and equal keys, in
/// order, is the only reuse this route allows: the same placeholder ids and the same grid with different
/// embedding bytes is a different picture, and it blocks reuse across it.
inline bool pictures_match(const std::vector<uint64_t>& checkpoint_keys, const std::vector<uint64_t>& keys,
                           const std::vector<CellSpan>& spans, uint32_t cells) {
    std::vector<uint64_t> covered;
    bool splits = false;
    if (!pictures_under_checkpoint(keys, spans, cells, covered, splits)) return false;
    return covered == checkpoint_keys;
}

inline bool pictures_match(const std::vector<uint64_t>& checkpoint_keys, const Plan& request, uint32_t cells) {
    return pictures_match(checkpoint_keys, request.keys, request.spans, cells);
}

/// What one unit of a picture run needs from the model code: the rows to embed in place of the placeholder cells,
/// and this owner's (t, h, w) table for the cells of the run.  The serving adapter fills it just before it calls a
/// prefill or step callback and clears it right after, so a callback's signature - and every run without a picture -
/// stays exactly what it was.
struct Handoff {
    // rows[cell] is the picture row to embed in place of the placeholder at that cell, null where the cell holds
    // its own token.  Indexed from cell 0, the same way Prefill::embd_rows is, so a model side can take it as is.
    const float* const* rows = nullptr;
    uint32_t row_cells = 0;
    const int32_t* table = nullptr;  // (t, h, w) per cell, table_cells cells from cell 0
    uint32_t table_cells = 0;
};

/// A checkpoint ledger: the pictures a set of committed cells holds, in prompt order.
struct Ledger {
    std::vector<uint64_t> keys;
    std::vector<CellSpan> spans;
    bool holds() const { return !keys.empty(); }
    void clear() { keys.clear(); spans.clear(); }
};

/// True when the ledger holds this very picture - the same cells and the same bytes - in this very place.  A
/// ledger whose boundary falls inside the span is not a hold: reuse has to stop before the span.
inline bool holds_picture(const Ledger& ledger, const CellSpan& span, uint64_t key) {
    for (size_t i = 0; i < ledger.spans.size() && ledger.spans[i].begin <= span.begin; ++i)
        if (ledger.spans[i] == span && ledger.keys[i] == key) return true;
    return false;
}

inline void keep_pictures_under(Ledger& ledger, uint32_t cells) {
    size_t kept = 0;
    while (kept < ledger.spans.size() && ledger.spans[kept].end <= cells) ++kept;
    ledger.keys.resize(kept);
    ledger.spans.resize(kept);
}

inline bool pictures_under_checkpoint(const Ledger& ledger, uint32_t cells, std::vector<uint64_t>& covered,
                                      bool& splits_a_picture) {
    return pictures_under_checkpoint(ledger.keys, ledger.spans, cells, covered, splits_a_picture);
}

inline bool pictures_match(const Ledger& ledger, const Plan& request, uint32_t cells) {
    return pictures_match(ledger.keys, request.keys, request.spans, cells);
}

} // namespace strata::program::orin_shared_vision
