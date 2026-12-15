// Linux fast path for small uncompressed NPZ files. All numeric arrays have
// already been encoded as contiguous NPY header + payload by NumPy/Python.
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>
#include <vector>
#include <zlib.h>

namespace {
using Buffer = std::vector<unsigned char>;

void u16(Buffer& b, uint32_t x) {
    b.push_back(x & 255);
    b.push_back((x >> 8) & 255);
}

void u32(Buffer& b, uint32_t x) {
    u16(b, x);
    u16(b, x >> 16);
}

int store(const char* path, const Buffer& data) {
    thread_local Buffer check;
    check.resize(data.size() + 1);
    int fd = open(path, O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0666);
    if (fd < 0) return errno;
    int error = 0;
    for (size_t at = 0; at < data.size();) {
        ssize_t n = write(fd, data.data()+at, data.size()-at);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            error = n ? errno : EIO;
            break;
        }
        at += n;
    }
    if (!error) {
        ssize_t n;
        do { n = pread(fd, check.data(), check.size(), 0); } while (n < 0 && errno == EINTR);
        if (n < 0) error = errno;
        else if (size_t(n) != data.size() || memcmp(data.data(), check.data(), data.size()))
            error = EIO;
    }
    if (close(fd) && !error) error = errno;
    return error;
}
} // namespace

// ABI: triples of null-terminated filename, NPY header and binary array.
// Both binary strings have explicit lengths. Pointers live only for this call.
extern "C" int save_npz(const char* path, size_t count, const char* const* fields,
                        const size_t* sizes) noexcept {
    if (count >= 65535) return EOVERFLOW;
    try {
        thread_local Buffer data, index;
        data.clear();
        index.clear();
        for (size_t i = 0; i < count; ++i) {
            const char* name = fields[3*i];
            const auto* header = reinterpret_cast<const Bytef*>(fields[3*i+1]);
            const auto* bytes = reinterpret_cast<const Bytef*>(fields[3*i+2]);
            size_t h = sizes[2*i], n = sizes[2*i+1], len = strlen(name);
            if (len > 65535 || h > UINT32_MAX || n > UINT32_MAX ||
                data.size() + 30 + len + h + n >= UINT32_MAX) return EOVERFLOW;
            uint32_t offset = data.size();
            uint32_t crc = crc32(crc32(0, header, h), bytes, n);
            u32(data, 0x04034b50);
            u32(index, 0x02014b50);
            u16(index, 20);
            for (Buffer* b : {&data, &index}) {
                u16(*b, 20); u16(*b, 0x800); u16(*b, 0); // stored, UTF-8
                u16(*b, 0); u16(*b, 33); // 1980-01-01
                u32(*b, crc); u32(*b, h+n); u32(*b, h+n);
                u16(*b, len); u16(*b, 0);
            }
            u16(index, 0); u16(index, 0); u16(index, 0);
            u32(index, 0); u32(index, offset);
            index.insert(index.end(), name, name+len);
            data.insert(data.end(), name, name+len);
            data.insert(data.end(), header, header+h);
            data.insert(data.end(), bytes, bytes+n);
        }
        if (data.size() + index.size() + 22 >= UINT32_MAX) return EOVERFLOW;
        uint32_t directory = data.size();
        data.insert(data.end(), index.begin(), index.end());
        u32(data, 0x06054b50); u16(data, 0); u16(data, 0);
        u16(data, count); u16(data, count);
        u32(data, index.size()); u32(data, directory); u16(data, 0);
        return store(path, data);
    } catch (...) {
        return ENOMEM;
    }
}
