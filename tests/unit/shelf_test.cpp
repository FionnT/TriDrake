#include "run/prompt_reader.h"
#include "run/shelf.h"
#include "test.h"
#include <cstring>
#include <map>
#include <random>

using namespace tridrake;

namespace {

constexpr int ROOM = 40000;

// A cache of which a row is one number, and a conversation of which every row is known
struct Cache {
    std::vector<int> row = std::vector<int>(ROOM);
    Shelf shelf{{[](int from, int to) { return size_t(to - from) * sizeof(int); },
                 [this](int from, int to, uint8_t* data, bool back) {
                     if (back)
                         memcpy(&row[from], data, size_t(to - from) * sizeof(int));
                     else
                         memcpy(data, &row[from], size_t(to - from) * sizeof(int));
                 }}};

    Cache() {
        shelf.most = 1 << 30;
        shelf.leave = 0;
    }

    static int value(int who, int i) { return who * 100000 + i; }

    // the conversation `who` grows from n to `to` tokens
    void write(int who, int n, int to) {
        shelf.make_room(to);
        for (int i = n; i < to; ++i) row[i] = value(who, i);
    }

    bool holds(int who, int n) const {
        for (int i = 0; i < n; ++i)
            if (row[i] != value(who, i)) return false;
        return true;
    }

    uint64_t put(int n) {
        shelf.put({std::vector<int>(size_t(n)), nullptr, {}, {}});
        return shelf.items().empty() ? 0 : shelf.items().back()->id;
    }
};

} // namespace

TEST(a_short_question_moves_only_the_rows_it_needs) {
    Cache c;
    c.write(1, 0, 30000);
    const uint64_t id = c.put(30000);
    CHECK(c.shelf.bytes() == 0);
    c.write(2, 0, 500);
    CHECK(c.shelf.bytes() == Shelf::STEP * sizeof(int));
    c.write(2, 500, 2100); // a long answer
    CHECK(c.shelf.bytes() == 2 * Shelf::STEP * sizeof(int));
    Conversation back;
    CHECK(c.shelf.take(id, back) && back.tokens.size() == 30000);
    CHECK(c.holds(1, 30000));
    CHECK(c.shelf.bytes() == 0 && c.shelf.items().empty());
    CHECK(!c.shelf.take(id, back));
}

TEST(conversations_come_back_whole_in_any_order) {
    std::mt19937 rnd(7);
    Cache c;
    std::map<uint64_t, std::pair<int, int>> waiting; // who, tokens
    int who = 1, n = 0, people = 1;
    bool good = true;
    for (int step = 0; step < 3000 && good; ++step) {
        const int more = rnd() % 4 ? int(rnd() % 300) : int(rnd() % 15000);
        const int to = std::min(ROOM, n + more);
        c.write(who, n, to);
        n = to;
        if (rnd() % 3) continue;
        if (n) waiting[c.put(n)] = {who, n};
        n = 0;
        if (waiting.size() > 6 || (!waiting.empty() && rnd() % 2)) {
            auto it = waiting.begin();
            std::advance(it, rnd() % waiting.size());
            Conversation back;
            good = c.shelf.take(it->first, back) && (int) back.tokens.size() == it->second.second;
            std::tie(who, n) = it->second;
            waiting.erase(it);
            good = good && c.holds(who, n);
        } else
            who = ++people;
    }
    CHECK(good);
    CHECK(c.shelf.items().size() == waiting.size());
}

TEST(when_memory_is_short_the_long_conversation_stays) {
    Cache c;
    c.shelf.most = 3 * Shelf::STEP * sizeof(int);
    c.write(1, 0, 30000);
    const uint64_t main = c.put(30000);
    for (int k = 2; k < 8; ++k) { // small questions, each with a text of its own
        c.write(k, 0, 1500);
        c.put(1500);
        CHECK(c.shelf.bytes() <= c.shelf.most);
    }
    Conversation back;
    CHECK(c.shelf.take(main, back) && c.holds(1, 30000));
    // but not for ever, and what does not fit is not kept
    c.put(30000);
    c.write(9, 0, 30000);
    CHECK(c.shelf.items().empty() && c.shelf.bytes() == 0);
}

TEST(a_shelf_gives_memory_back_to_other_programs) {
    Cache c;
    c.shelf.leave = 0;
    c.write(1, 0, 5000);
    c.put(5000);
    c.shelf.give_back();
    CHECK(c.shelf.items().size() == 1);
    c.shelf.leave = 1e6; // GiB: never so much is free
    c.shelf.give_back();
    CHECK(c.shelf.items().empty() && c.shelf.bytes() == 0);
}

TEST(a_shelf_without_memory_keeps_nothing) {
    Cache c;
    c.shelf.most = 0;
    c.write(1, 0, 100);
    c.put(100);
    CHECK(c.shelf.items().empty());
}

TEST(a_cache_that_becomes_shorter_loses_no_conversation) {
    Cache c;
    c.write(1, 0, 30000);
    const uint64_t id = c.put(30000);
    c.write(2, 0, 3000);
    c.put(3000);
    c.shelf.most = 1000 * sizeof(int);
    CHECK(!c.shelf.leave_behind(4096)); // there is no memory for the long one, and it stays where it is
    CHECK(c.shelf.items().size() == 2);
    c.shelf.most = 1 << 30;
    CHECK(c.shelf.leave_behind(4096));
    std::fill(c.row.begin() + 4096, c.row.end(), -1); // these rows are gone
    CHECK(c.shelf.items().size() == 2);
    Conversation back;
    CHECK(c.shelf.take(id, back) && c.holds(1, 30000));
}

// texts that part from each other further and further on: every time another beginning is shared
TEST(only_two_shared_beginnings_are_remembered) {
    constexpr int MARKS = 2;
    std::vector<int> places; // where they lie in the text
    int lasting = 0;
    auto remember = [&](int at, bool shared) {
        const bool lasts = shared && lasting == (int) places.size();
        const int gone = PromptReader::drops((int) places.size(), lasting, MARKS, shared);
        if (gone >= 0)
            places.erase(places.begin() + gone);
        else if (lasts)
            ++lasting;
        places.push_back(at);
    };
    for (int at = 1100; at < 50000; at += 1100) {
        places.resize(lasting); // going back drops the ordinary ones
        remember(at, true);
        CHECK(lasting <= PromptReader::SHARED && places.front() == 1100 && places.back() == at);
        for (int k = 1; k < 5; ++k) remember(at + 100 * k, false);
        CHECK(places.size() <= size_t(PromptReader::SHARED + MARKS));
    }
}
