#pragma once

#include <cstdint>

struct llama_file_read_sample {
    uint64_t read_api_ns = 0;
    uint64_t read_api_calls = 0;
    uint64_t read_api_bytes = 0;
    bool read_api_measured = false;
    uint64_t reader_queue_ns = 0;
};

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>
#include <cstdio>

// staging buffer size for direct I/O reads, 64MB works well for NVMe drives
#define LLAMA_DIRECT_IO_BUFFER_SIZE (64 * 1024 * 1024)

struct llama_file;
struct llama_mmap;
struct llama_mlock;

using llama_files  = std::vector<std::unique_ptr<llama_file>>;
using llama_mmaps  = std::vector<std::unique_ptr<llama_mmap>>;
using llama_mlocks = std::vector<std::unique_ptr<llama_mlock>>;

struct llama_file {
    llama_file(const char * fname, const char * mode, bool use_direct_io = false);
    llama_file(FILE * file);
    ~llama_file();

    size_t tell() const;
    size_t size() const;

    int file_id() const; // fileno overload

    void seek(size_t offset, int whence) const;

    void read_raw(void * ptr, size_t len);
    void read_exact_at(size_t offset, void * ptr, size_t len, llama_file_read_sample * sample = nullptr);
    size_t retained_bytes() const;
    void read_raw_unsafe(void * ptr, size_t len);
    void read_aligned_chunk(void * dest, size_t size);
    uint32_t read_u32();

    void write_raw(const void * ptr, size_t len) const;
    void write_u32(uint32_t val) const;

    size_t read_alignment() const;
    bool has_direct_io() const;
private:
    friend class llama_overlapped_reader;
    struct impl;
    std::unique_ptr<impl> pimpl;
};

// Expert-only positional reads. Returning (including on failure) relinquishes all OS access to dst.
class llama_overlapped_reader {
public:
    struct statistics {
        uint64_t demand = 0, prefetch = 0, requested_bytes = 0, completed_bytes = 0;
        uint64_t immediate = 0, pending = 0, errors = 0, cancellations = 0;
        uint64_t queue_ns = 0, service_ns = 0, wall_ns = 0;
        uint64_t lane_waits = 0, lane_wait_ns = 0;
        uint64_t demand_service_ns = 0, prefetch_service_ns = 0;
        unsigned peak_in_flight = 0, peak_lanes = 0;
    };
    llama_overlapped_reader(const llama_files & files, unsigned lanes, bool timing, bool reserve_demand = false);
    ~llama_overlapped_reader();
    static size_t retained_bytes(size_t shards, unsigned lanes);
    void read(size_t shard, uint64_t offset, void * dst, size_t bytes, bool prefetch, llama_file_read_sample * sample);
    void stop() noexcept;
    statistics stats() const;
private:
    struct impl;
    std::unique_ptr<impl> state;
};

struct llama_mmap {
    // list of [first, last) byte ranges within a file
    using ranges = std::vector<std::pair<size_t, size_t>>;

    llama_mmap(const llama_mmap &) = delete;
    llama_mmap(struct llama_file * file, size_t prefetch = (size_t) -1, bool numa = false,
               const ranges & lazy_ranges = {});
    ~llama_mmap();

    size_t size() const;
    void * addr() const;

    void unmap_fragment(size_t first, size_t last);

    static const bool SUPPORTED;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

struct llama_mlock {
    llama_mlock();
    ~llama_mlock();

    void init(void * ptr);
    void grow_to(size_t target_size);

    static const bool SUPPORTED;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

struct llama_memory_range {
    const void * addr;
    size_t size;
};

using llama_memory_ranges = std::vector<llama_memory_range>;

// Prefetch the host pages covering these memory ranges.
void llama_prefetch(llama_memory_ranges mr);

size_t llama_path_max();
