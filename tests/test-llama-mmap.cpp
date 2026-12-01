#include "testing.h"

#include "../src/llama-mmap.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <malloc.h>
#include <windows.h>
#include <winioctl.h>
#include <future>
#include <array>
#include <mutex>
#include <condition_variable>
#include <thread>
#endif

static constexpr size_t test_file_size = LLAMA_DIRECT_IO_BUFFER_SIZE + 3*1024*1024 + 1;
static constexpr size_t test_io_size   = 1024*1024;

static uint8_t test_byte(size_t offset) {
    // Mix high offset bits into each byte to detect repeated chunks.
    uint64_t value = offset;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return static_cast<uint8_t>(value ^ (value >> 31));
}

static bool matches(const void * data, size_t offset, size_t size) {
    const auto * bytes = static_cast<const uint8_t *>(data);
    for (size_t i = 0; i < size; ++i) {
        if (bytes[i] != test_byte(offset + i)) {
            return false;
        }
    }
    return true;
}

static void check_test_pattern(testing & t) {
    uint8_t buffer[256];
    for (size_t i = 0; i < sizeof(buffer); ++i) {
        buffer[i] = test_byte(i);
    }
    t.assert_true("reject data repeated after 512 KiB", !matches(buffer, 512 * 1024, sizeof(buffer)));
    t.assert_true("reject data repeated after a direct I/O chunk", !matches(buffer, LLAMA_DIRECT_IO_BUFFER_SIZE, sizeof(buffer)));
}

struct temporary_file {
    std::filesystem::path path;

    temporary_file() {
        const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
        path = std::filesystem::temp_directory_path() / ("test-llama-mmap-" + std::to_string(now) + ".bin");
    }

    ~temporary_file() {
        std::error_code error;
        std::filesystem::remove(path, error);
    }
};

struct aligned_buffer {
    void * data = nullptr;

    aligned_buffer(size_t alignment, size_t size) {
        alignment = std::max(alignment, alignof(std::max_align_t));
#if defined(_WIN32)
        data = _aligned_malloc(size, alignment);
#else
        if (posix_memalign(&data, alignment, size) != 0) {
            data = nullptr;
        }
#endif
    }

    ~aligned_buffer() {
#if defined(_WIN32)
        _aligned_free(data);
#else
        free(data);
#endif
    }

    aligned_buffer(const aligned_buffer &) = delete;
    aligned_buffer & operator=(const aligned_buffer &) = delete;
};

static void write_test_file(const std::filesystem::path & path) {
    std::ofstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("failed to create test file");
    }

    std::vector<uint8_t> buffer(test_io_size);
    for (size_t offset = 0; offset < test_file_size; offset += buffer.size()) {
        const size_t size = std::min(buffer.size(), test_file_size - offset);
        for (size_t i = 0; i < size; ++i) {
            buffer[i] = test_byte(offset + i);
        }
        file.write(reinterpret_cast<const char *>(buffer.data()), size);
        if (!file) {
            throw std::runtime_error("failed to write test file");
        }
    }
}

static void check_file(testing & t, const std::filesystem::path & path, bool use_direct_io) {
    llama_file file(path.string().c_str(), "rb", use_direct_io);
    if (use_direct_io && !file.has_direct_io()) {
        t.skip("direct I/O is unavailable for the test file");
        return;
    }
    t.assert_equal("requested I/O mode", use_direct_io, file.has_direct_io());
    t.assert_equal(test_file_size, file.size());
    t.assert_true("read alignment is nonzero", file.read_alignment() != 0);

    const size_t alignment = file.read_alignment();
    const std::vector<std::pair<size_t, size_t>> ranges = {
        { 0, 1 },
        { 1, 31 },
        { alignment - 1, alignment + 3 },
        { LLAMA_DIRECT_IO_BUFFER_SIZE - 11, 27 },
        { test_file_size - 31, 31 },
        { 1, LLAMA_DIRECT_IO_BUFFER_SIZE + 31 },
        { 1, test_file_size - 1 },
        {0, test_file_size}
    };
    for (const auto & range : ranges) {
        std::vector<uint8_t> buffer(range.second);
        file.seek(range.first, SEEK_SET);
        file.read_raw(buffer.data(), buffer.size());
        t.assert_equal("I/O mode after read", use_direct_io, file.has_direct_io());
        t.assert_true("read expected bytes", matches(buffer.data(), range.first, buffer.size()));
        t.assert_equal(range.first + range.second, file.tell());
    }

    std::vector<uint8_t> buffer(test_io_size - 1);
    file.seek(0, SEEK_SET);
    for (size_t offset = 0; offset < test_file_size; offset += buffer.size()) {
        const size_t size = std::min(buffer.size(), test_file_size - offset);
        file.read_raw(buffer.data(), size);
        t.assert_equal("I/O mode after sequential read", use_direct_io, file.has_direct_io());
        t.assert_true("sequential read expected bytes", matches(buffer.data(), offset, size));
        t.assert_equal(offset + size, file.tell());
    }

    const size_t unsafe_size = ((LLAMA_DIRECT_IO_BUFFER_SIZE + 3 * alignment - 1) / alignment) * alignment;
    aligned_buffer buffer_aligned(alignment, unsafe_size);
    t.assert_true("allocate aligned buffer", buffer_aligned.data != nullptr);
    if (buffer_aligned.data != nullptr) {
        const size_t offset = 7 * alignment;
        file.seek(offset, SEEK_SET);
        file.read_raw_unsafe(buffer_aligned.data, unsafe_size);
        t.assert_equal("I/O mode after unsafe read", use_direct_io, file.has_direct_io());
        t.assert_true("unsafe read expected bytes", matches(buffer_aligned.data, offset, unsafe_size));
        t.assert_equal(offset + unsafe_size, file.tell());

        const size_t final_offset = (test_file_size - 1) & ~(alignment - 1);
        file.seek(final_offset, SEEK_SET);
        file.read_raw_unsafe(buffer_aligned.data, alignment);
        t.assert_equal("I/O mode after unsafe EOF read", use_direct_io, file.has_direct_io());
        t.assert_true("unsafe EOF read expected bytes", matches(buffer_aligned.data, final_offset, test_file_size - final_offset));
        t.assert_equal(test_file_size, file.tell());
    }
}

static void check_direct_io_fallback(testing & t, const std::filesystem::path & path) {
    llama_file file(path.string().c_str(), "rb", true);
    if (!file.has_direct_io()) {
        t.skip("direct I/O is unavailable for the test file");
        return;
    }
    t.assert_true("direct I/O is enabled before fallback", file.has_direct_io());

    const size_t alignment = file.read_alignment();
    aligned_buffer buffer(alignment, alignment + 1);
    if (!t.assert_true("allocate aligned buffer", buffer.data != nullptr)) {
        return;
    }
    auto * unaligned = static_cast<uint8_t *>(buffer.data) + 1;
    const size_t offset = 7 * alignment;
    file.seek(offset, SEEK_SET);
    file.read_raw_unsafe(unaligned, alignment);

#ifdef _WIN32
    t.assert_true("unaligned read disables direct I/O", !file.has_direct_io());
    t.assert_equal(size_t(1), file.read_alignment());
#endif
    t.assert_true("fallback read expected bytes", matches(unaligned, offset, alignment));
    t.assert_equal(offset + alignment, file.tell());

    file.read_raw(unaligned, alignment);
#ifdef _WIN32
    t.assert_true("subsequent read stays buffered", !file.has_direct_io());
#endif
    t.assert_true("subsequent read expected bytes", matches(unaligned, offset + alignment, alignment));
    t.assert_equal(offset + 2 * alignment, file.tell());
}

static void check_mmap(testing & t, const std::filesystem::path & path) {
    if (!llama_mmap::SUPPORTED) {
        return;
    }

    llama_file file(path.string().c_str(), "rb");
    llama_mmap mapping(&file, 0, false);
    t.assert_equal(test_file_size, mapping.size());
    const auto * data = static_cast<const uint8_t *>(mapping.addr());
    t.assert_true("mapping has an address", data != nullptr);
    if (data != nullptr) {
        t.assert_true("first byte", matches(data, 0, 1));
        t.assert_true("chunk boundary", matches(data + LLAMA_DIRECT_IO_BUFFER_SIZE - 11, LLAMA_DIRECT_IO_BUFFER_SIZE - 11, 27));
        t.assert_true("last bytes", matches(data + test_file_size - 31, test_file_size - 31, 31));
    }
}

#if defined(_WIN32)
#ifdef LLAMA_TEST_OVERLAPPED_IO
namespace llama_test_overlapped_io {
BOOL read(HANDLE, LPVOID, DWORD, LPDWORD, LPOVERLAPPED);
BOOL result(HANDLE, LPOVERLAPPED, LPDWORD, BOOL);
BOOL cancel(HANDLE, LPOVERLAPPED);
DWORD wait_event(HANDLE, DWORD);
void waiting_for_lane();

struct fixture {
    struct operation {
        OVERLAPPED * op = nullptr;
        HANDLE file = nullptr;
        uint8_t * destination = nullptr;
        DWORD size = 0, error = ERROR_SUCCESS;
    };
    std::mutex mutex;
    std::condition_variable changed;
    std::array<operation, 4> operations{};
    size_t submitted = 0, reaped = 0, drain_calls = 0, lane_waiters = 0;
    bool cancel_requested = false, immediate = false, release = false, force_timeout = false;
    bool cancellation_target_valid = false;
};
static fixture * active = nullptr;

BOOL read(HANDLE file, LPVOID data, DWORD bytes, LPDWORD transferred, LPOVERLAPPED op) {
    if (!active) return ReadFile(file, data, bytes, transferred, op);
    auto & test = *active;
    std::lock_guard<std::mutex> lock(test.mutex);
    auto & item = test.operations.at(test.submitted++);
    item = {op, file, static_cast<uint8_t *>(data), bytes, ERROR_SUCCESS};
    test.changed.notify_all();
    if (test.immediate || test.release) {
        std::fill_n(item.destination, bytes, uint8_t(0x5a));
        SetEvent(op->hEvent);
        return TRUE;
    }
    SetLastError(ERROR_IO_PENDING);
    return FALSE;
}

BOOL result(HANDLE file, LPOVERLAPPED op, LPDWORD bytes, BOOL wait) {
    if (!active) return GetOverlappedResult(file, op, bytes, wait);
    auto & test = *active;
    {
        std::lock_guard<std::mutex> lock(test.mutex);
        ++test.drain_calls;
        test.changed.notify_all();
    }
    if (WaitForSingleObject(op->hEvent, wait ? 10000 : 0) != WAIT_OBJECT_0) {
        SetLastError(ERROR_IO_INCOMPLETE);
        return FALSE;
    }
    std::lock_guard<std::mutex> lock(test.mutex);
    auto item = std::find_if(test.operations.begin(), test.operations.end(), [=](const fixture::operation & request) {
        return request.op == op && request.file == file;
    });
    if (item == test.operations.end()) std::abort();
    ++test.reaped;
    item->op = nullptr;
    *bytes = item->error == ERROR_SUCCESS ? item->size : 0;
    SetLastError(item->error);
    return item->error == ERROR_SUCCESS;
}

BOOL cancel(HANDLE file, LPOVERLAPPED op) {
    if (!active) return CancelIoEx(file, op);
    auto & test = *active;
    std::lock_guard<std::mutex> lock(test.mutex);
    test.cancel_requested = true;
    test.cancellation_target_valid = std::any_of(test.operations.begin(), test.operations.end(),
        [=](const fixture::operation & item) { return item.op && item.file == file && (!op || item.op == op); });
    return TRUE; // The test chooses the terminal outcome and when to signal it.
}

DWORD wait_event(HANDLE event, DWORD timeout) {
    return active && active->force_timeout ? WAIT_TIMEOUT : WaitForSingleObject(event, timeout);
}

void waiting_for_lane() {
    if (!active) return;
    std::lock_guard<std::mutex> lock(active->mutex);
    ++active->lane_waiters;
    active->changed.notify_all();
}
} // namespace llama_test_overlapped_io

static void check_overlapped_stop(testing & t, const std::filesystem::path & path) {
    using namespace llama_test_overlapped_io;
    using namespace std::chrono_literals;
    llama_files files;
    files.push_back(std::make_unique<llama_file>(path.string().c_str(), "rb"));
    fixture test;
    struct active_fixture {
        explicit active_fixture(fixture & test) { active = &test; }
        ~active_fixture() { active = nullptr; }
    } activation(test);
    {
        llama_overlapped_reader reader(files, 2, false);
        const auto submit = [&](size_t offset) {
            return std::async(std::launch::async, [&, offset] {
                std::array<uint8_t, 8> data{};
                try {
                    reader.read(0, offset, data.data(), data.size(), false, nullptr);
                    return std::all_of(data.begin(), data.end(), [](uint8_t byte) { return byte == 0x5a; }) ? 1 : -1;
                } catch (const std::runtime_error &) {
                    return 0;
                }
            });
        };
        auto first = submit(0);
        auto second = submit(8);
        bool both_pending;
        {
            std::unique_lock<std::mutex> lock(test.mutex);
            both_pending = test.changed.wait_for(lock, 5s, [&] { return test.submitted == 2; });
        }
        auto queued = submit(16);
        bool queued_before_stop;
        {
            std::unique_lock<std::mutex> lock(test.mutex);
            queued_before_stop = test.changed.wait_for(lock, 5s, [&] { return test.lane_waiters == 1; });
        }
        reader.stop();
        const bool queue_woke = queued.wait_for(5s) == std::future_status::ready;
        const bool buffers_retained = first.wait_for(0s) != std::future_status::ready &&
                                      second.wait_for(0s) != std::future_status::ready;
        {
            std::lock_guard<std::mutex> lock(test.mutex);
            test.release = true;
            for (size_t i = 0; i < test.submitted; ++i) {
                auto & item = test.operations[i];
                item.error = i == 0 ? ERROR_OPERATION_ABORTED : ERROR_SUCCESS;
                if (i == 1) std::fill_n(item.destination, item.size, uint8_t(0x5a));
                SetEvent(item.op->hEvent);
            }
        }
        const auto a = first.get(), b = second.get();
        const auto blocked = queued.get();
        const auto stats = reader.stats();
        t.assert_true("two operations pending before stop", both_pending);
        t.assert_true("lane waiter entered before stop and woke", queued_before_stop && queue_woke && blocked == 0);
        t.assert_true("both destinations live until terminal completion", buffers_retained);
        t.assert_true("cancel races with normal completion", a + b == 1 && a >= 0 && b >= 0);
        t.assert_true("each pending operation drained exactly once",
            test.cancel_requested && test.cancellation_target_valid && test.reaped == 2);
        t.assert_equal(2u, stats.peak_in_flight);
        t.assert_equal(uint64_t(1), stats.cancellations);
        t.assert_equal(uint64_t(1), stats.pending);
    }
    test.submitted = test.reaped = 0;
    test.immediate = true;
    llama_overlapped_reader fresh(files, 1, false);
    std::array<uint8_t, 8> data{};
    fresh.read(0, 0, data.data(), data.size(), false, nullptr);
    t.assert_true("reinitialized Reader returns immediate data",
        std::all_of(data.begin(), data.end(), [](uint8_t byte) { return byte == 0x5a; }));
    t.assert_equal(uint64_t(1), fresh.stats().immediate);
    t.assert_equal(0u, fresh.stats().peak_in_flight);

    test.submitted = test.reaped = 0;
    test.immediate = test.release = false;
    auto reuse = std::async(std::launch::async, [&] {
        fresh.read(0, 0, data.data(), data.size(), false, nullptr);
        fresh.read(0, 8, data.data(), data.size(), false, nullptr);
    });
    {
        std::unique_lock<std::mutex> lock(test.mutex);
        if (!test.changed.wait_for(lock, 5s, [&] { return test.submitted >= 1; })) std::abort();
        const HANDLE previous_event = test.operations[0].op->hEvent;
        SetEvent(previous_event);
        if (!test.changed.wait_for(lock, 5s, [&] { return test.submitted == 2; })) std::abort();
        const HANDLE new_event = test.operations[1].op ? test.operations[1].op->hEvent : nullptr;
        if (!new_event) {
            t.assert_true("new operation retained until its own signal", false);
        } else {
            const auto new_state = WaitForSingleObject(new_event, 0);
            SetEvent(new_event);
            t.assert_true("reused lane cleared the earlier completion signal",
                previous_event == new_event && new_state == WAIT_TIMEOUT);
        }
    }
    reuse.get();
    t.assert_equal(uint64_t(2), fresh.stats().pending);

    test.submitted = test.reaped = test.drain_calls = 0;
    test.cancel_requested = test.cancellation_target_valid = false;
    test.force_timeout = true;
    auto timed = std::async(std::launch::async, [&] {
        try {
            fresh.read(0, 0, data.data(), data.size(), false, nullptr);
            return false;
        } catch (const std::runtime_error &) {
            return true;
        }
    });
    {
        std::unique_lock<std::mutex> lock(test.mutex);
        if (!test.changed.wait_for(lock, 5s, [&] { return test.drain_calls == 1; })) std::abort();
        t.assert_true("timeout cancels its exact pending request",
            test.cancel_requested && test.cancellation_target_valid && test.reaped == 0);
        t.assert_true("timeout cannot return before delayed completion", timed.wait_for(0s) != std::future_status::ready);
        test.operations[0].error = ERROR_OPERATION_ABORTED;
        SetEvent(test.operations[0].op->hEvent);
    }
    t.assert_true("timed-out read reports failure after draining", timed.get() && test.reaped == 1);
    test.force_timeout = false;

    for (const unsigned lanes : {2u, 4u}) {
        test.submitted = test.reaped = test.lane_waiters = 0;
        llama_overlapped_reader reserved(files, lanes, false, true);
        const auto launch = [&](bool prefetch) {
            return std::async(std::launch::async, [&, prefetch] {
                std::array<uint8_t, 8> buffer{};
                reserved.read(0, 0, buffer.data(), buffer.size(), prefetch, nullptr);
            });
        };
        const size_t prefetch_count = lanes == 2 ? 1 : 2;
        std::vector<std::future<void>> prefetched;
        for (size_t i = 0; i < prefetch_count; ++i) prefetched.push_back(launch(true));
        {
            std::unique_lock<std::mutex> lock(test.mutex);
            if (!test.changed.wait_for(lock, 5s, [&] { return test.submitted == prefetch_count; })) std::abort();
        }
        std::future<void> extra_prefetch;
        if (lanes == 2) {
            extra_prefetch = launch(true);
            std::unique_lock<std::mutex> lock(test.mutex);
            if (!test.changed.wait_for(lock, 5s, [&] { return test.lane_waiters == 1; })) std::abort();
            t.assert_equal(prefetch_count, test.submitted);
        }
        auto demand = launch(false);
        {
            std::unique_lock<std::mutex> lock(test.mutex);
            if (!test.changed.wait_for(lock, 5s, [&] { return test.submitted == prefetch_count + 1; })) std::abort();
            SetEvent(test.operations[prefetch_count].op->hEvent);
        }
        const bool demand_completed = demand.wait_for(5s) == std::future_status::ready;
        {
            std::lock_guard<std::mutex> lock(test.mutex);
            for (size_t i = 0; i < prefetch_count; ++i) SetEvent(test.operations[i].op->hEvent);
        }
        demand.get();
        for (auto & request : prefetched) request.get();
        if (extra_prefetch.valid()) {
            {
                std::unique_lock<std::mutex> lock(test.mutex);
                if (!test.changed.wait_for(lock, 5s, [&] { return test.submitted == prefetch_count + 2; })) std::abort();
                SetEvent(test.operations[prefetch_count + 1].op->hEvent);
            }
            extra_prefetch.get();
            t.assert_equal(uint64_t(1), reserved.stats().lane_waits);
        }
        t.assert_true("Demand completes while Prefetch reads still pending", demand_completed);
        t.assert_equal(unsigned(prefetch_count + 1), reserved.stats().peak_in_flight);
    }
}
#endif

static void check_overlapped(testing & t, const std::filesystem::path & path) {
    temporary_file sparse;
    constexpr uint64_t high_offset = (uint64_t(1) << 32) + 123;
    const HANDLE file = CreateFileW(sparse.path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, 0, nullptr);
    if (file == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot create sparse fixture");
    DWORD transferred = 0;
    const bool marked = DeviceIoControl(file, FSCTL_SET_SPARSE, nullptr, 0, nullptr, 0, &transferred, nullptr);
    constexpr char marker[] = "64-bit Expert offset";
    LARGE_INTEGER position{};
    position.QuadPart = high_offset;
    const bool written = marked && SetFilePointerEx(file, position, nullptr, FILE_BEGIN) &&
        WriteFile(file, marker, sizeof(marker), &transferred, nullptr) && transferred == sizeof(marker);
    CloseHandle(file);
    if (!marked) {
        t.skip("fixture filesystem does not support sparse files");
        return;
    }
    if (!written) throw std::runtime_error("cannot write sparse fixture");
    llama_files files;
    files.push_back(std::make_unique<llama_file>(path.string().c_str(), "rb"));
    files.push_back(std::make_unique<llama_file>(sparse.path.string().c_str(), "rb"));
    for (unsigned lanes : {1u, 2u, 4u}) {
        llama_overlapped_reader reader(files, lanes, true);
        std::vector<std::future<bool>> jobs;
        for (size_t i = 0; i < 8; ++i) {
            jobs.emplace_back(std::async(std::launch::async, [&, i] {
                std::vector<uint8_t> data(test_io_size);
                reader.read(0, i * 12345, data.data(), data.size(), i % 2, nullptr);
                return matches(data.data(), i * 12345, data.size());
            }));
        }
        for (auto & job : jobs) t.assert_true("parallel exact read matches source", job.get());
        char expected[sizeof(marker)], actual[sizeof(marker)];
        files[1]->read_exact_at(high_offset, expected, sizeof(expected));
        reader.read(1, high_offset, actual, sizeof(actual), false, nullptr);
        t.assert_true("second shard matches sync above 4 GiB", std::equal(std::begin(expected), std::end(expected), actual));
        const auto rejects = [&](size_t shard, uint64_t offset, size_t bytes) {
            try {
                reader.read(shard, offset, actual, bytes, false, nullptr);
                return false;
            } catch (const std::runtime_error &) {
                return true;
            }
        };
        t.assert_true("EOF rejected", rejects(1, high_offset + sizeof(marker), 1));
        t.assert_true("out-of-range shard rejected", rejects(2, 0, 1));
        t.assert_true("out-of-range offset rejected", rejects(0, UINT64_MAX, 1));
        t.assert_true("cross-EOF read rejected", rejects(1, high_offset, sizeof(marker) + 1));
        reader.stop();
        t.assert_true("stopped reader rejects valid work", rejects(1, high_offset, 1));
        const auto stats = reader.stats();
        t.assert_equal(uint64_t(9), stats.immediate + stats.pending);
        t.assert_equal(uint64_t(5), stats.errors);
        t.assert_equal(uint64_t(4), stats.prefetch);
        t.assert_equal(uint64_t(8 * test_io_size + sizeof(marker)), stats.completed_bytes);
        t.assert_true("pending requests bounded by lanes", stats.peak_in_flight <= lanes);
    }
    llama_overlapped_reader reader(files, 1, false);
    // Preserve the Reader's original range snapshot while shortening the actual file.
    const HANDLE writer = CreateFileW(sparse.path.c_str(), GENERIC_WRITE,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, 0, nullptr);
    if (writer == INVALID_HANDLE_VALUE) {
        t.skip("filesystem denied concurrent fixture truncation");
        return;
    }
    position.QuadPart = high_offset + 1;
    const bool truncated = SetFilePointerEx(writer, position, nullptr, FILE_BEGIN) && SetEndOfFile(writer);
    CloseHandle(writer);
    if (!truncated) throw std::runtime_error("cannot truncate sparse fixture");
    char data[sizeof(marker)];
    for (const uint64_t offset : {high_offset, high_offset + 1}) {
        bool rejected = false;
        try {
            reader.read(1, offset, data, 2, false, nullptr);
        } catch (const std::runtime_error &) {
            rejected = true;
        }
        t.assert_true("OS short read or EOF rejected after range validation", rejected);
    }
    t.assert_equal(uint64_t(2), reader.stats().errors);
}
#endif

int main() {
    testing t;
    temporary_file test_file;
    t.test("test_pattern", [&] (testing & t) { check_test_pattern(t); });
    t.test("write_test_file", [&] (testing &) { write_test_file(test_file.path); });

    t.test("llama_file.buffered", [&] (testing & t) { check_file(t, test_file.path, false); });
    t.test("llama_file.direct", [&] (testing & t) { check_file(t, test_file.path, true); });
    t.test("llama_file.direct_fallback", [&] (testing & t) { check_direct_io_fallback(t, test_file.path); });
    t.test("llama_mmap", [&] (testing & t) { check_mmap(t, test_file.path); });
#ifdef _WIN32
    t.test("llama_file.overlapped", [&] (testing & t) { check_overlapped(t, test_file.path); });
#ifdef LLAMA_TEST_OVERLAPPED_IO
    t.test("llama_file.overlapped_stop", [&] (testing & t) { check_overlapped_stop(t, test_file.path); });
#endif
#endif
    return t.summary();
}
