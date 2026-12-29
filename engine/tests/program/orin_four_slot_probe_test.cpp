#include "strata/program/orin_four_slot_probe.hpp"
#include <cassert>
#include <cstdint>
#include <sstream>
#include <vector>

int main() {
    using namespace strata::program::orin_four_slot;
    Request r;
    auto parse_line = [&](const char* s) { return parse(s, 8, 100, r); };
    assert(parse_line("QUIT") && r.command == Command::quit);
    assert(parse_line("NEW 3") && r.command == Command::acquire && r.slot == 3);
    assert(parse_line("DROP 1 18446744073709551615") && r.command == Command::drop && r.generation == UINT64_MAX);
    assert(parse_line("RUN 0 1 2 1,2,3") && r.command == Command::run && r.prompt.size() == 3);
    assert(parse_line("RUN 0 1 0 1,2,3,4,5,6,7,8"));
    assert(parse_line("RUN 0 1 8 1") && r.new_tokens == 8); // admitted/rejected by reservation, not the parser
    for (const char* s : {"NEW 4", "NEW 0 ", "NEW 0 1", "NEW 4 1", "NEW bad 1", "DROP 0 0", "DROP 0 1 ",
                          "RUN 0 1 9 1", "RUN 0 1 0 ", "RUN 0 1 0 1,", "RUN 0 1 0 ,1",
                          "RUN 0 1 0 100", "RUN 0 1 0 -1", "RUN 0 18446744073709551616 0 1",
                          "RUN 0 1 0 1 2", "QUIT "}) assert(!parse_line(s));
    assert(extends({}, {}));
    assert(extends({1, 2}, {1, 2}));
    assert(extends({1, 2}, {1, 2, 3}));
    assert(!extends({1, 2}, {1}));
    assert(!extends({1, 2}, {1, 3}));
    std::istringstream in("abcdefghijkl\nNEW 0\nQUIT");
    std::string line;
    assert(read_line(in,line,5) && line.empty());
    assert(read_line(in,line,5) && line == "NEW 0");
    assert(!read_line(in,line,5)); // incomplete last frame does not execute
}
