// Host-only checks of the Orin shared serving picture plan: the wire clause, the embedding records, the
// qwen4 (t, h, w) layout, the per-cell rotary shift, and the image identity a checkpoint may be reused against.
// No CUDA here; these prove the plan and its refusals, not the model's numerics.
#include "strata/program/orin_shared_vision.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace vision = strata::program::orin_shared_vision;

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_fail;
        return;
    }
    std::printf("ok:   %s\n", what);
}

void append_record(std::vector<uint8_t>& file, uint32_t rows, uint32_t nx, uint32_t ny, uint32_t width,
                   const std::vector<float>& values) {
    const int32_t header[5] = {(int32_t) vision::kRecordMagic, (int32_t) rows, (int32_t) nx, (int32_t) ny,
                               (int32_t) width};
    const size_t at = file.size();
    file.resize(at + sizeof header);
    std::memcpy(file.data() + at, header, sizeof header);
    for (float value : values) {
        const size_t here = file.size();
        file.resize(here + sizeof(float));
        std::memcpy(file.data() + here, &value, sizeof(float));
    }
}

std::vector<float> flatten(const std::vector<uint8_t>& file) {
    std::vector<float> out;
    for (size_t at = 0; at + 4 <= file.size(); at += 4) {
        float value = 0.0f;
        std::memcpy(&value, file.data() + at, sizeof(float));
        out.push_back(value);
    }
    return out;
}

void wire_clause_cases() {
    std::vector<vision::ImageSource> out;
    check(vision::parse_image_clause("0123456789abcdef:4:6", out) && out.size() == 1 && out[0].nx == 4 &&
          out[0].ny == 6 && out[0].id == "0123456789abcdef", "one picture parses");
    check(vision::parse_image_clause("0000000000000001:4:6;0000000000000002:1:1", out) && out.size() == 2 &&
          out[1].nx == 1 && out[1].ny == 1, "two pictures parse in prompt order");
    check(!vision::parse_image_clause("0123456789ABCDEF:4:6", out), "an uppercase id is refused");
    check(!vision::parse_image_clause("0123456789abcde:4:6", out), "a 15-char id is refused");
    check(!vision::parse_image_clause("../secret:4:6", out), "a path on the wire is refused");
    check(!vision::parse_image_clause("0123456789abcdef:0:6", out), "a zero grid is refused");
    check(!vision::parse_image_clause("0123456789abcdef:4096:4096", out), "a grid over the per-axis bound is refused");
    check(!vision::parse_image_clause("0123456789abcdef:200:200", out), "a picture over the cell bound is refused");
    check(!vision::parse_image_clause("0123456789abcdef:4:6;", out), "a trailing separator is refused");
    check(!vision::parse_image_clause("0123456789abcdef:4", out), "a missing grid axis is refused");
    check(!vision::parse_image_clause("0123456789abcdef:4:6:9", out), "an extra field is refused");
    std::string many;
    for (uint32_t i = 0; i <= vision::kMaxImagesPerOwner; ++i) {
        if (i) many += ";";
        many += "0123456789abcdef:1:1";
    }
    check(!vision::parse_image_clause(many, out), "more pictures than the owner bound are refused");
    std::string eight;
    for (uint32_t i = 0; i < vision::kMaxImagesPerOwner; ++i) {
        if (i) eight += ";";
        eight += "0123456789abcdef:1:1";
    }
    check(vision::parse_image_clause(eight, out) && out.size() == vision::kMaxImagesPerOwner,
          "the bound itself is accepted");
}

// A picture of nx columns x ny rows, with distinguishable float bytes.
std::vector<float> picture_rows(uint32_t nx, uint32_t ny, uint32_t width, float base) {
    std::vector<float> rows;
    rows.reserve((size_t) nx * ny * width);
    for (uint32_t j = 0; j < nx * ny; ++j)
        for (uint32_t d = 0; d < width; ++d) rows.push_back(base + (float) (j * 16 + d));
    return rows;
}

void record_cases() {
    const uint32_t width = 8;
    std::vector<uint8_t> file;
    append_record(file, 24, 4, 6, width, picture_rows(4, 6, width, 1.0f));
    append_record(file, 1, 1, 1, width, picture_rows(1, 1, width, 9.0f));
    std::vector<vision::ImageRecord> records;
    std::string err;
    std::vector<float> embeddings = flatten(file);
    check(vision::read_records(file, width, records, err) && records.size() == 2 && records[0].rows == 24 &&
          records[1].offset == 24 * width, "two records read, the second after the first");
    check(records[1].begin(embeddings) == embeddings.data() + 24 * width, "a record points at its own floats");

    std::vector<uint8_t> bad_magic = file;
    bad_magic[0] = 'X';
    check(!vision::read_records(bad_magic, width, records, err), "a file that is not SVE1 is refused");

    std::vector<uint8_t> wrong_width = file;
    wrong_width[16] = (uint8_t) (width + 1);
    check(!vision::read_records(wrong_width, width, records, err), "a record of another width is refused");

    std::vector<uint8_t> bad_grid = file;
    bad_grid[8] = 23;  // rows no longer nx * ny
    check(!vision::read_records(bad_grid, width, records, err), "a grid that does not match its row count is refused");

    std::vector<uint8_t> truncated = file;
    truncated.resize(file.size() - 3);
    check(!vision::read_records(truncated, width, records, err), "a file ending inside a picture is refused");

    std::vector<uint8_t> half_header = file;
    half_header.resize(sizeof(int32_t) * 4);
    check(!vision::read_records(half_header, width, records, err), "a short header is refused");

    std::vector<uint8_t> empty;
    check(!vision::read_records(empty, width, records, err), "an empty file is refused");

    std::vector<uint8_t> oversized;
    append_record(oversized, 16384, 128, 128, 200000, std::vector<float>());
    check(!vision::read_records(oversized, 200000, records, err), "a picture over the per-picture bound is refused");
}

void key_cases() {
    const uint32_t width = 4;
    std::vector<uint8_t> a, b;
    append_record(a, 4, 2, 2, width, picture_rows(2, 2, width, 1.0f));
    append_record(b, 4, 2, 2, width, picture_rows(2, 2, width, 2.0f));
    std::vector<vision::ImageRecord> records;
    std::string err;
    std::vector<float> ea = flatten(a), eb = flatten(b);
    check(vision::read_records(a, width, records, err), "first key fixture reads");
    const uint64_t first = vision::image_key(records[0], ea);
    check(vision::read_records(a, width, records, err) && vision::image_key(records[0], ea) == first,
          "the same picture hashes the same way twice");
    check(vision::read_records(b, width, records, err) && vision::image_key(records[0], eb) != first,
          "the same grid with different bytes is a different picture");
    std::vector<uint8_t> other_grid;
    append_record(other_grid, 4, 4, 1, width, picture_rows(4, 1, width, 1.0f));
    check(vision::read_records(other_grid, width, records, err) && vision::image_key(records[0], ea) != first,
          "the same bytes with another grid is a different picture");
}

// ids: 3 text cells, a 4x6 picture (24 cells), 5 text cells.
std::vector<int64_t> sample_prompt() {
    std::vector<int64_t> ids = {11, 12, 13};
    for (uint32_t j = 0; j < 24; ++j) ids.push_back(vision::kImagePadToken);
    for (uint32_t j = 0; j < 5; ++j) ids.push_back(20 + (int64_t) j);
    return ids;
}

void plan_cases() {
    const uint32_t width = 4;
    std::vector<uint8_t> file;
    append_record(file, 24, 4, 6, width, picture_rows(4, 6, width, 1.0f));
    std::vector<vision::ImageRecord> records;
    std::vector<vision::ImageSource> sources{{"0123456789abcdef", 4, 6}};
    std::vector<float> embeddings = flatten(file);
    std::string err;
    check(vision::read_records(file, width, records, err), "plan fixture reads");
    const std::vector<int64_t> ids = sample_prompt();
    vision::Plan plan;
    check(vision::build_plan(ids, sources, records, embeddings, width, 1024, 1024, plan, err) && plan.active() &&
          plan.keys.size() == 1 && plan.spans.size() == 1, "a picture plan builds");
    check(plan.spans[0].begin == 3 && plan.spans[0].end == 27, "the picture holds the cells of its pad run");
    check(plan.embedding_bytes == 24 * width * sizeof(float), "the plan states the bytes it embeds");
    bool layout = plan.range_end == (uint32_t) ids.size() && plan.delta == 6 - 24;
    for (uint32_t cell = 0; cell < 3 && layout; ++cell)
        layout = layout && plan.rotary(cell, 0) == (int32_t) cell && plan.rotary(cell, 1) == (int32_t) cell &&
                 plan.rotary(cell, 2) == (int32_t) cell;
    for (uint32_t j = 0; j < 24 && layout; ++j) {
        const uint32_t cell = 3 + j;
        layout = layout && plan.rotary(cell, 0) == 3 && plan.rotary(cell, 1) == 3 + (int32_t) (j / 4) &&
                 plan.rotary(cell, 2) == 3 + (int32_t) (j % 4);
    }
    for (uint32_t j = 0; j < 5 && layout; ++j) {
        const uint32_t cell = 27 + j;
        const int32_t want = (int32_t) (3 + 6 + j);   // the text after the picture continues at p + max(nx, ny)
        layout = layout && plan.rotary(cell, 0) == want && plan.rotary(cell, 1) == want && plan.rotary(cell, 2) == want;
    }
    check(layout, "t = p, h = p + row, w = p + col, and the text after continues at p + max(nx, ny)");
    check(plan.rows[2] == nullptr && plan.rows[3] != nullptr &&
          plan.rows[27] == nullptr, "only the picture cells carry embedding rows");
    check(plan.rows[4] == plan.rows[3] + width, "picture rows are read in row-major order");
    check(plan.rotary(40, 0) == (int32_t) (40 + plan.delta), "a cell past the prompt rotates by cell + delta");
    check(plan.extend_to(40, 1024) && plan.range_end == 40 && plan.rotary(39, 2) == (int32_t) (39 + plan.delta),
          "the plan grows to the cells this owner has reached");
    check(!plan.extend_to(40, 30), "growing past the owner's cell bound is refused");

    std::vector<int64_t> short_run = ids;
    short_run.erase(short_run.begin() + 20);
    vision::Plan other;
    check(!vision::build_plan(short_run, sources, records, embeddings, width, 1024, 1024, other, err) &&
          err.find("23") != std::string::npos, "a run that is not the picture's cell count is refused");
    check(!vision::build_plan(ids, sources, records, embeddings, width + 1, 1024, 1024, other, err),
          "embeddings of another width are refused");
    std::vector<vision::ImageSource> wrong_grid{{"0123456789abcdef", 6, 4}};
    check(!vision::build_plan(ids, wrong_grid, records, embeddings, width, 1024, 1024, other, err) &&
          err.find("6x4") != std::string::npos, "a request grid that does not match the embeddings is refused");
    std::vector<vision::ImageSource> two{{"0123456789abcdef", 4, 6}, {"0000000000000002", 1, 1}};
    check(!vision::build_plan(ids, two, records, embeddings, width, 1024, 1024, other, err),
          "more pictures than the prompt holds are refused");
    std::vector<uint8_t> two_picture_file;
    append_record(two_picture_file, 24, 4, 6, width, picture_rows(4, 6, width, 1.0f));
    append_record(two_picture_file, 1, 1, 1, width, picture_rows(1, 1, width, 5.0f));
    std::vector<vision::ImageRecord> two_records;
    check(vision::read_records(two_picture_file, width, two_records, err) && two_records.size() == 2,
          "a two-picture file reads");
    check(!vision::build_plan(ids, sources, two_records, embeddings, width, 1024, 1024, other, err) &&
          err.find("names 1 pictures and the file holds 2") != std::string::npos,
          "more records than the request names pictures are refused");
    std::vector<int64_t> ends_in_picture = ids;
    ends_in_picture.resize(27);
    check(!vision::build_plan(ends_in_picture, sources, records, embeddings, width, 1024, 1024, other, err) &&
          err.find("end in a picture") != std::string::npos, "a prompt ending in a picture is refused");
    std::vector<int64_t> two_runs = ids;
    two_runs.insert(two_runs.begin() + 30, vision::kImagePadToken);
    two_runs.insert(two_runs.begin() + 31, vision::kImagePadToken);
    check(!vision::build_plan(two_runs, sources, records, embeddings, width, 1024, 1024, other, err),
          "a second picture run with no picture behind it is refused");
    check(!vision::build_plan(ids, sources, records, embeddings, width, 20, 1024, other, err),
          "a picture that does not fit the owner's cells is refused");
    check(!vision::build_plan(ids, sources, records, embeddings, width, 1024, 6, other, err),
          "a rotary position outside the model's rotary range is refused");
    std::vector<int64_t> text = {5, 6, 7};
    check(!vision::build_plan(text, sources, records, embeddings, width, 1024, 1024, other, err),
          "a text prompt with a picture named is refused");
    std::vector<vision::ImageSource> none;
    std::vector<vision::ImageRecord> no_records;
    check(vision::build_plan(text, none, no_records, embeddings, width, 1024, 1024, other, err) &&
          !other.active() && other.table.size() == 3 * 3 && other.spans.empty(),
          "a text prompt names no picture and gets no plan (the identity it always had)");
}

// The same prompt with a second, one-cell picture after the text.
std::vector<int64_t> sample_prompt2() {
    std::vector<int64_t> ids = sample_prompt();
    ids.push_back(vision::kImagePadToken);
    ids.push_back(99);
    return ids;
}

void checkpoint_cases() {
    const uint32_t width = 4;
    std::vector<uint8_t> same, changed, far;
    append_record(same, 24, 4, 6, width, picture_rows(4, 6, width, 1.0f));
    append_record(changed, 24, 4, 6, width, picture_rows(4, 6, width, 3.0f));
    append_record(far, 24, 4, 6, width, picture_rows(4, 6, width, 1.0f));
    append_record(far, 1, 1, 1, width, picture_rows(1, 1, width, 4.0f));
    std::vector<vision::ImageRecord> records, later_records;
    std::string err;
    std::vector<float> embeddings = flatten(same), changed_bytes = flatten(changed), later_bytes = flatten(far);
    check(vision::read_records(same, width, records, err), "checkpoint fixture reads");
    const std::vector<int64_t> ids = sample_prompt();
    vision::Plan saved, unchanged, different, later;
    const std::vector<vision::ImageSource> one{{"0123456789abcdef", 4, 6}};
    const std::vector<vision::ImageSource> two{{"0123456789abcdef", 4, 6}, {"0000000000000002", 1, 1}};
    check(vision::build_plan(ids, one, records, embeddings, width, 1024, 1024, saved, err) &&
          vision::build_plan(ids, one, records, embeddings, width, 1024, 1024, unchanged, err),
          "two runs of the same picture build the same plan");
    check(vision::read_records(changed, width, records, err) &&
          vision::build_plan(ids, one, records, changed_bytes, width, 1024, 1024, different, err),
          "the changed picture builds a plan of the same shape");
    check(saved.keys != different.keys, "the changed picture has a different identity");
    check(saved.spans == different.spans && saved.table == different.table,
          "the same placeholder layout gives the same cells and the same rotary table");

    std::vector<uint64_t> covered;
    bool splits = false;
    check(vision::pictures_under_checkpoint(saved, 27, covered, splits) && covered == saved.keys,
          "a checkpoint at the end of the picture covers it");
    check(vision::pictures_match(saved.keys, unchanged, 27), "an unchanged picture restores");
    check(!vision::pictures_match(saved.keys, different, 27), "a changed picture blocks reuse across itself");
    splits = false;
    check(!vision::pictures_under_checkpoint(saved, 20, covered, splits) && splits,
          "a checkpoint inside a picture is refused rather than half-compared");
    covered.clear();
    covered.clear();
    check(vision::pictures_under_checkpoint(saved, 3, covered, splits) && covered.empty(),
          "a checkpoint in front of the picture covers no picture");
    covered.clear();
    check(vision::pictures_under_checkpoint(saved, 28, covered, splits) && covered.size() == 1 &&
          covered[0] == saved.keys[0],
          "a checkpoint past the picture still names the picture it covers");
    check(!vision::pictures_match(saved.keys, unchanged, 3),
          "a record that covered a picture is not reusable by a request that stops before it");
    check(vision::pictures_match(std::vector<uint64_t>{}, unchanged, 3), "a record with no picture is reusable below the picture");

    check(vision::read_records(far, width, later_records, err) && later_records.size() == 2 &&
          vision::build_plan(sample_prompt2(), two, later_records, later_bytes, width, 1024, 1024, later, err),
          "a prompt with a second picture builds two identities");
    check(later.keys[0] == saved.keys[0] && later.keys[1] != saved.keys[0],
          "the first picture keeps its identity and the second is its own");
    check(vision::pictures_match(saved.keys, later, 27),
          "a checkpoint that stops at the first picture is reusable when a later picture changed");
    check(vision::pictures_match(later.keys, later, 33), "the full picture set restores at its own depth");
    check(!vision::pictures_match(saved.keys, later, 33),
          "a checkpoint holding one picture is not reusable against two pictures under it");
}

void distinct_owner_cases() {
    const uint32_t width = 2;
    std::vector<uint8_t> file_a, file_b;
    append_record(file_a, 24, 4, 6, width, picture_rows(4, 6, width, 1.0f));
    append_record(file_b, 24, 6, 4, width, picture_rows(6, 4, width, 1.0f));
    std::vector<vision::ImageRecord> records_a, records_b;
    std::string err;
    std::vector<float> ea = flatten(file_a), eb = flatten(file_b);
    std::vector<int64_t> ids;
    for (uint32_t j = 0; j < 24; ++j) ids.push_back(vision::kImagePadToken);
    for (uint32_t j = 0; j < 8; ++j) ids.push_back(30 + (int64_t) j);
    vision::Plan a, b;
    const std::vector<vision::ImageSource> sa{{"0000000000000001", 4, 6}};
    const std::vector<vision::ImageSource> sb{{"0000000000000002", 6, 4}};
    check(vision::read_records(file_a, width, records_a, err) && records_a[0].nx == 4 && records_a[0].ny == 6,
          "owner A's fixture reads its grid");
    check(vision::read_records(file_b, width, records_b, err) && records_b[0].nx == 6 && records_b[0].ny == 4,
          "owner B's fixture reads its grid");
    check(vision::build_plan(ids, sa, records_a, ea, width, 1024, 1024, a, err) &&
          vision::build_plan(ids, sb, records_b, eb, width, 1024, 1024, b, err),
          "two owners with the same placeholder layout build plans");
    bool differs = false;
    for (uint32_t cell = 0; cell < 24 && !differs; ++cell)
        differs = a.rotary(cell, 1) != b.rotary(cell, 1) || a.rotary(cell, 2) != b.rotary(cell, 2);
    check(differs, "distinct grids give distinct rotary coordinates for the same cells");
    check(a.delta == b.delta && a.spans == b.spans,
          "the cells stay the same while the rotary coordinates differ");
    check(a.keys != b.keys, "distinct pictures are distinct identities");
    check(a.rotary(4, 1) != b.rotary(4, 1) && a.rotary(4, 2) != b.rotary(4, 2),
          "a row/column read differs between the owners at the same cell");
    check(a.rotary(30, 0) == (int32_t) (30 + a.delta) && b.rotary(30, 0) == (int32_t) (30 + b.delta),
          "each owner's text cells follow that owner's own shift");
}

} // namespace

int main() {
    wire_clause_cases();
    record_cases();
    key_cases();
    plan_cases();
    checkpoint_cases();
    distinct_owner_cases();
    if (g_fail) {
        std::printf("picture plan host checks: %d failed\n", g_fail);
        return 1;
    }
    std::printf("picture plan host checks: wire clause, records, identity, layout, refusals, and checkpoint reuse passed\n");
    return 0;
}
