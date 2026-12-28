// Conversations that wait while the engine works on another one, so that nobody has to read them again.
//
// Every conversation uses the rows of the cache from row 0 on. One that is put aside leaves its rows where they are at first. Only what the
// next conversation is about to overwrite is copied away, piece by piece. So a short question beside a long text costs little time and memory.
#pragma once
#include "run/place.h"
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <vector>

namespace tridrake {

struct Conversation {
    std::vector<int> tokens;
    std::shared_ptr<const Place> end;               // after the last token
    std::deque<std::shared_ptr<const Place>> marks; // earlier places, the last one at the end
    std::vector<int> extra_ids;                     // the drafter's, see there
    int lasting = 0;                                // so many of the marks are shared beginnings
};

class Shelf {
public:
    static constexpr int STEP = 2048; // rows are moved in pieces of so many

    // How to copy rows [from, to) of the cache to `data`, or back. `from` is a multiple of STEP.
    struct Rows {
        std::function<size_t(int from, int to)> bytes;
        std::function<void(int from, int to, uint8_t* data, bool back)> copy;
    };

    explicit Shelf(Rows rows) : rows(std::move(rows)) {}

    size_t most = 0;  // bytes for all conversations together; 0 = nothing is kept
    double leave = 3; // GiB of free memory that stay free

    // One conversation on the shelf. `id` stays the same as long as it is there.
    struct Item {
        uint64_t id;
        Conversation c;

        int size() const { return (int) c.tokens.size(); }

    private:
        friend class Shelf;

        struct Piece {
            int from, to;
            std::unique_ptr<uint8_t[]> data;
        };

        std::vector<Piece> pieces; // rows [0, left)
        int left = 0;              // rows from here on are still in the cache
        size_t bytes = 0;          // of the pieces
        double worth = 0;
    };

    const std::vector<std::unique_ptr<Item>>& items() const { return kept; }

    // c's rows lie in the cache now. When memory is short, the conversations go first that are quickest to read again and have waited longest.
    void put(Conversation c);
    // Takes it from the shelf and puts its rows back into the cache. false: it is not there any more.
    bool take(uint64_t id, Conversation& c);
    // before rows [0, end) of the cache are overwritten
    void make_room(int end);
    // before rows from `end` on are given up. false: a conversation still has some there, and there is no memory to move it without dropping one
    bool leave_behind(int end);

    // Other programs may have taken memory since: drops conversations until `leave` is free again. Call it from time to time.
    void give_back() { fits(0, nullptr); }

    size_t bytes() const; // places that several conversations share count once

private:
    bool move_out(Item& x, int end);
    bool fits(size_t more,
              const Item* wanted); // makes it fit by dropping others; false if `wanted` would have to go itself
    void drop(const Item* x);

    Rows rows;
    std::vector<std::unique_ptr<Item>> kept;
    size_t used = 0; // by pieces
    uint64_t last_id = 0;
    double clock =
        0; // what the last dropped one was worth: grows, so that nothing stays for ever only because it is long
};

} // namespace tridrake
