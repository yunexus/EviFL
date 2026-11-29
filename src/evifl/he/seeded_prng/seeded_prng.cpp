// Seedable external random-number engine for OpenFHE (deterministic encryption with a fixed seed).
//
// On Linux with g++, OpenFHE allows the built-in engine to be replaced via
// PseudoRandomNumberGenerator::InitPRNGEngine(library path): it dlopens the library, takes createEngineInstance() and
// calls it to create a PRNG instance the first time each thread needs random numbers.
// It must be called before the process first uses random numbers (key generation); later calls have no effect.
//
// The library is also a small extension loaded from Python (ctypes):
//   fl_init_engine(path of this library)   make OpenFHE use the engine of this library
//   fl_set_seed(32 bytes)                  enter seed mode: afterwards the random numbers of all threads come from
//                                          one ChaCha20 stream determined by the seed
//   fl_clear_seed()                        leave seed mode
// Outside seed mode every instance uses its own ChaCha20 stream keyed from std::random_device (system randomness,
// like the built-in engine).
// In seed mode numbers are taken from the one stream in call order, so results are reproducible only when the order
// of draws is fixed (single-threaded sampling during encryption); this is verified by the tests.
#include <atomic>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <random>
#include <string>

#include "utils/prng/prng.h"

namespace lbcrypto {
class PseudoRandomNumberGenerator {
public:
    static void InitPRNGEngine(const std::string& libPath);
};
}  // namespace lbcrypto

namespace {

inline uint32_t rotl(uint32_t x, int n) { return (x << n) | (x >> (32 - n)); }

#define QR(a, b, c, d)                                   \
    a += b; d ^= a; d = rotl(d, 16);                     \
    c += d; b ^= c; b = rotl(b, 12);                     \
    a += b; d ^= a; d = rotl(d, 8);                      \
    c += d; b ^= c; b = rotl(b, 7);

// ChaCha20 (block function of RFC 8439), nonce fixed to 0, 64-bit block counter; used as a deterministic cryptographic PRG
class ChaCha20 {
public:
    void init(const uint32_t key[8]) {
        static const uint32_t c[4] = {0x61707865, 0x3320646e, 0x79622d32, 0x6b206574};
        std::memcpy(st_, c, sizeof(c));
        std::memcpy(st_ + 4, key, 32);
        st_[12] = st_[13] = st_[14] = st_[15] = 0;
        pos_ = 16;
    }
    uint32_t next() {
        if (pos_ == 16) {
            refill();
            pos_ = 0;
        }
        return buf_[pos_++];
    }

private:
    void refill() {
        uint32_t x[16];
        std::memcpy(x, st_, sizeof(x));
        for (int i = 0; i < 10; ++i) {
            QR(x[0], x[4], x[8], x[12]) QR(x[1], x[5], x[9], x[13]) QR(x[2], x[6], x[10], x[14]) QR(x[3], x[7], x[11], x[15])
            QR(x[0], x[5], x[10], x[15]) QR(x[1], x[6], x[11], x[12]) QR(x[2], x[7], x[8], x[13]) QR(x[3], x[4], x[9], x[14])
        }
        for (int i = 0; i < 16; ++i) buf_[i] = x[i] + st_[i];
        if (++st_[12] == 0) ++st_[13];
    }
    uint32_t st_[16];
    uint32_t buf_[16];
    int pos_ = 16;
};

std::atomic<bool> g_seeded{false};
std::mutex g_mu;
ChaCha20 g_seeded_stream;
std::atomic<uint64_t> g_seeded_draws{0};
std::atomic<uint64_t> g_instances{0};

class SeededEngine : public PRNG {
public:
    SeededEngine() {
        std::random_device rd;
        uint32_t key[8];
        for (auto& k : key) k = rd();
        own_.init(key);
        ++g_instances;
    }
    result_type operator()() override {
        if (g_seeded.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lock(g_mu);
            ++g_seeded_draws;
            return g_seeded_stream.next();
        }
        return own_.next();
    }

private:
    ChaCha20 own_;
};

}  // namespace

extern "C" {

PRNG* createEngineInstance() { return new SeededEngine(); }

int fl_init_engine(const char* lib_path) {
    try {
        lbcrypto::PseudoRandomNumberGenerator::InitPRNGEngine(std::string(lib_path));
    } catch (...) {
        return 1;
    }
    return 0;
}

void fl_set_seed(const uint8_t* seed32) {
    std::lock_guard<std::mutex> lock(g_mu);
    uint32_t key[8];
    std::memcpy(key, seed32, 32);
    g_seeded_stream.init(key);
    g_seeded_draws = 0;
    g_seeded.store(true, std::memory_order_release);
}

void fl_clear_seed() {
    std::lock_guard<std::mutex> lock(g_mu);
    g_seeded.store(false, std::memory_order_release);
    uint32_t zero[8] = {0};
    g_seeded_stream.init(zero);
}

uint64_t fl_seeded_draws() { return g_seeded_draws.load(); }
uint64_t fl_engine_instances() { return g_instances.load(); }

}  // extern "C"
