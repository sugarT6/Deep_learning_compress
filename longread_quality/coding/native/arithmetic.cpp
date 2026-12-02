// Integer E1/E2/E3 arithmetic coding, with the 32-bit interval convention
// used by the original repository's QRC1 range encoder and decoder.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <new>
#include <vector>

namespace {

constexpr unsigned state_bits = 32;
constexpr std::uint64_t half = 1ULL << 31;
constexpr std::uint64_t quarter = half / 2;
constexpr std::uint64_t three_quarters = 3 * quarter;
constexpr std::int64_t max_total = 65536;

enum Status { success, invalid_cdf, invalid_symbol, invalid_stream, out_of_memory };
enum class Step { stable, lower, upper, underflow };

struct Interval {
    std::uint64_t low = 0;
    std::uint64_t high = (1ULL << state_bits) - 1;

    std::uint64_t width() const { return high - low + 1; }
    bool contains(std::uint64_t code) const { return low <= code && code <= high; }

    void narrow(std::uint64_t begin, std::uint64_t end, std::uint64_t total) {
        const auto span = width();
        high = low + span * end / total - 1;
        low += span * begin / total;
    }

    Step renormalize() {
        if (high < half) {
            shift(0);
            return Step::lower;
        }
        if (low >= half) {
            shift(half);
            return Step::upper;
        }
        if (low >= quarter && high < three_quarters) {
            shift(quarter);
            return Step::underflow;
        }
        return Step::stable;
    }

    void shift(std::uint64_t offset) {
        low = (low - offset) << 1;
        high = ((high - offset) << 1) | 1;
    }
};

bool valid_cdf(const std::int64_t* row, std::size_t columns) {
    return row[0] == 0 && row[columns - 1] > 0 && row[columns - 1] <= max_total &&
           std::is_sorted(row, row + columns);
}

struct EncoderState {
    Interval interval;
    std::uint64_t pending = 0;
    std::uint64_t bit_count = 0;
    std::uint64_t symbol_count = 0;
    unsigned partial = 0;
    unsigned used = 0;
};

struct Encoder {
    EncoderState state;
    std::vector<std::uint8_t> bytes;
    bool finished = false;

    void write(unsigned bits, unsigned count) {
        state.partial = (state.partial << count) | bits;
        state.used += count;
        state.bit_count += count;
        if (state.used == 8) {
            bytes.push_back(static_cast<std::uint8_t>(state.partial));
            state.partial = 0;
            state.used = 0;
        }
    }

    void emit(unsigned bit) {
        write(bit, 1);
        while (state.pending) {
            const auto count = static_cast<unsigned>(
                std::min<std::uint64_t>(state.pending, 8 - state.used));
            write(bit == 0 ? (1U << count) - 1 : 0, count);
            state.pending -= count;
        }
    }

    Status encode(const std::int64_t* cdfs, const std::int64_t* symbols,
                  std::size_t rows, std::size_t columns) {
        for (std::size_t index = 0; index < rows; ++index) {
            const auto* row = cdfs + index * columns;
            const auto symbol = symbols[index];
            if (!valid_cdf(row, columns)) return invalid_cdf;
            if (symbol < 0 || static_cast<std::uint64_t>(symbol) >= columns - 1 ||
                row[symbol] == row[symbol + 1]) return invalid_symbol;

            state.interval.narrow(row[symbol], row[symbol + 1], row[columns - 1]);
            for (auto step = state.interval.renormalize(); step != Step::stable;
                 step = state.interval.renormalize()) {
                if (step == Step::underflow) {
                    ++state.pending;
                } else {
                    emit(step == Step::upper);
                }
            }
        }
        state.symbol_count += rows;
        return success;
    }

    void finalize() {
        if (state.symbol_count) {
            ++state.pending;
            emit(state.interval.low >= quarter);
            if (state.used) {
                bytes.push_back(static_cast<std::uint8_t>(state.partial << (8 - state.used)));
            }
        }
        finished = true;
    }
};

struct Decoder {
    Interval interval;
    const std::uint8_t* bytes;
    std::uint64_t bit_count;
    std::uint64_t remaining;
    std::uint64_t position = 0;
    std::uint64_t code = 0;

    Decoder(const std::uint8_t* bytes, std::uint64_t bit_count, std::uint64_t symbols)
        : bytes(bytes), bit_count(bit_count), remaining(symbols) {
        if (symbols) {
            for (unsigned bit = 0; bit < state_bits; ++bit) code = (code << 1) | read();
        }
    }

    unsigned read() {
        // The final interval disambiguates the stream under zero extension.
        if (position == bit_count) return 0;
        const auto bit = (bytes[position / 8] >> (7 - position % 8)) & 1U;
        ++position;
        return bit;
    }

    Status decode(const std::int64_t* cdfs, std::int64_t* symbols,
                  std::size_t rows, std::size_t columns) {
        if (rows > remaining) return invalid_stream;
        for (std::size_t index = 0; index < rows; ++index) {
            const auto* row = cdfs + index * columns;
            if (!valid_cdf(row, columns)) return invalid_cdf;
            if (!interval.contains(code)) return invalid_stream;
            const auto total = row[columns - 1];
            const auto scaled = ((code - interval.low + 1) * total - 1) / interval.width();
            const auto symbol = std::upper_bound(row, row + columns,
                                                  static_cast<std::int64_t>(scaled)) - row - 1;
            symbols[index] = symbol;
            interval.narrow(row[symbol], row[symbol + 1], total);
            for (auto step = interval.renormalize(); step != Step::stable;
                 step = interval.renormalize()) {
                if (step == Step::upper) code -= half;
                if (step == Step::underflow) code -= quarter;
                code = (code << 1) | read();
            }
        }
        remaining -= rows;
        return success;
    }
};

}  // namespace

extern "C" {

unsigned lr_arithmetic_abi() { return 1; }

Encoder* lr_encoder_open() { return new (std::nothrow) Encoder; }

void lr_encoder_close(Encoder* encoder) { delete encoder; }

int lr_encoder_write(Encoder* encoder, const std::int64_t* cdfs,
                     const std::int64_t* symbols, std::size_t rows, std::size_t columns) {
    if (encoder->finished || rows > std::numeric_limits<std::uint64_t>::max() -
                                      encoder->state.symbol_count) return invalid_stream;
    const auto saved_state = encoder->state;
    const auto saved_size = encoder->bytes.size();
    Status status;
    try {
        status = encoder->encode(cdfs, symbols, rows, columns);
    } catch (const std::exception&) {
        status = out_of_memory;
    }
    if (status != success) {
        encoder->state = saved_state;
        encoder->bytes.resize(saved_size);
    }
    return status;
}

int lr_encoder_finish(Encoder* encoder, const std::uint8_t** data, std::size_t* size,
                      std::uint64_t* bits, std::uint64_t* symbols) {
    if (!encoder->finished) {
        const auto saved_state = encoder->state;
        const auto saved_size = encoder->bytes.size();
        try {
            encoder->finalize();
        } catch (const std::exception&) {
            encoder->state = saved_state;
            encoder->bytes.resize(saved_size);
            return out_of_memory;
        }
    }
    *data = encoder->bytes.data();
    *size = encoder->bytes.size();
    *bits = encoder->state.bit_count;
    *symbols = encoder->state.symbol_count;
    return success;
}

Decoder* lr_decoder_open(const std::uint8_t* data, std::uint64_t bits, std::uint64_t symbols) {
    return new (std::nothrow) Decoder(data, bits, symbols);
}

void lr_decoder_close(Decoder* decoder) { delete decoder; }

int lr_decoder_read(Decoder* decoder, const std::int64_t* cdfs,
                    std::int64_t* symbols, std::size_t rows, std::size_t columns) {
    auto next = *decoder;
    const auto status = next.decode(cdfs, symbols, rows, columns);
    if (status == success) *decoder = next;
    return status;
}

}  // extern "C"
