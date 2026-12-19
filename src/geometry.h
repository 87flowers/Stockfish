/*
  Stockfish, a UCI chess playing engine derived from Glaurung 2.1
  Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)

  Stockfish is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  Stockfish is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

#ifndef GEOMETRY_H_INCLUDED
#define GEOMETRY_H_INCLUDED

#include <array>
#include <tuple>

#include "types.h"

namespace Stockfish {
namespace Geometry {

constexpr auto Permuations = []() constexpr {
    constexpr std::array<std::tuple<i8, i8>, 64> offsets{{
      {2, -1},  {1, 0},   {2, 0},   {3, 0},   {4, 0},   {5, 0},   {6, 0},   {7, 0},    // N
      {2, 1},   {1, 1},   {2, 2},   {3, 3},   {4, 4},   {5, 5},   {6, 6},   {7, 7},    // NE
      {1, 2},   {0, 1},   {0, 2},   {0, 3},   {0, 4},   {0, 5},   {0, 6},   {0, 7},    // E
      {-1, 2},  {-1, 1},  {-2, 2},  {-3, 3},  {-4, 4},  {-5, 5},  {-6, 6},  {-7, 7},   // SE
      {-2, 1},  {-1, 0},  {-2, 0},  {-3, 0},  {-4, 0},  {-5, 0},  {-6, 0},  {-7, 0},   // S
      {-2, -1}, {-1, -1}, {-2, -2}, {-3, -3}, {-4, -4}, {-5, -5}, {-6, -6}, {-7, -7},  // SW
      {-1, -2}, {0, -1},  {0, -2},  {0, -3},  {0, -4},  {0, -5},  {0, -6},  {0, -7},   // W
      {1, -2},  {1, -1},  {2, -2},  {3, -3},  {4, -4},  {5, -5},  {6, -6},  {7, -7},   // NW
    }};

    std::array<std::array<Square, SQUARE_NB>, SQUARE_NB> permutations{};
    for (Square focus = SQ_A1; focus <= SQ_H8; ++focus)
    {
        for (int i = 0; i < 64; ++i)
        {
            const auto rank = static_cast<Rank>(rank_of(focus) + std::get<0>(offsets[i]));
            const auto file = static_cast<File>(file_of(focus) + std::get<1>(offsets[i]));
            permutations[focus][i] =
              (rank >= RANK_NB || file >= FILE_NB) ? SQ_NONE : make_square(file, rank);
        }
    }
    return permutations;
}();

enum PieceBit : u8 {
    PBIT_WHITE_PAWN = 0b00000001,
    PBIT_BLACK_PAWN = 0b00000010,
    PBIT_PAWN       = 0b00000011,
    PBIT_KNIGHT     = 0b00000100,
    PBIT_BISHOP     = 0b00001000,
    PBIT_ROOK       = 0b00010000,
    PBIT_QUEEN      = 0b00100000,
    PBIT_KING       = 0b01000000,
    PBIT_NONE       = 0b10000000,
};

constexpr PieceBit operator|(PieceBit a, PieceBit b) {
    return static_cast<PieceBit>(static_cast<u8>(a) | static_cast<u8>(b));
}

constexpr auto PieceToPieceBit = [] {
    std::array<PieceBit, 16> lut{};
    lut[W_PAWN]   = PBIT_WHITE_PAWN;
    lut[B_PAWN]   = PBIT_BLACK_PAWN;
    lut[W_KNIGHT] = PBIT_KNIGHT;
    lut[B_KNIGHT] = PBIT_KNIGHT;
    lut[W_BISHOP] = PBIT_BISHOP;
    lut[B_BISHOP] = PBIT_BISHOP;
    lut[W_ROOK]   = PBIT_ROOK;
    lut[B_ROOK]   = PBIT_ROOK;
    lut[W_QUEEN]  = PBIT_QUEEN;
    lut[B_QUEEN]  = PBIT_QUEEN;
    lut[W_KING]   = PBIT_KING;
    lut[B_KING]   = PBIT_KING;
    return lut;
}();

constexpr auto IncomingThreatsMask = [] {
    // PBIT_KING removed due to no king threats
    constexpr auto ORTH      = PBIT_QUEEN | PBIT_ROOK;
    constexpr auto DIAG      = PBIT_QUEEN | PBIT_BISHOP;
    constexpr auto ORTH_NEAR = PBIT_QUEEN | PBIT_ROOK;
    constexpr auto WHTE_PAWN = PBIT_QUEEN | PBIT_BISHOP | PBIT_WHITE_PAWN;
    constexpr auto BLCK_PAWN = PBIT_QUEEN | PBIT_BISHOP | PBIT_BLACK_PAWN;

    return std::array<PieceBit, 64>{
      PBIT_KNIGHT, ORTH_NEAR, ORTH, ORTH, ORTH, ORTH, ORTH, ORTH,  // N
      PBIT_KNIGHT, BLCK_PAWN, DIAG, DIAG, DIAG, DIAG, DIAG, DIAG,  // NE
      PBIT_KNIGHT, ORTH_NEAR, ORTH, ORTH, ORTH, ORTH, ORTH, ORTH,  // E
      PBIT_KNIGHT, WHTE_PAWN, DIAG, DIAG, DIAG, DIAG, DIAG, DIAG,  // SE
      PBIT_KNIGHT, ORTH_NEAR, ORTH, ORTH, ORTH, ORTH, ORTH, ORTH,  // S
      PBIT_KNIGHT, WHTE_PAWN, DIAG, DIAG, DIAG, DIAG, DIAG, DIAG,  // SW
      PBIT_KNIGHT, ORTH_NEAR, ORTH, ORTH, ORTH, ORTH, ORTH, ORTH,  // W
      PBIT_KNIGHT, BLCK_PAWN, DIAG, DIAG, DIAG, DIAG, DIAG, DIAG,  // NW
    };
}();

constexpr auto OutgoingThreatsMask = [] {
    std::array<u64, 16> mask{};
    mask[W_PAWN]   = 0b00000010'00000000'00000000'00000000'00000000'00000000'00000010'00000000;
    mask[B_PAWN]   = 0b00000000'00000000'00000010'00000000'00000010'00000000'00000000'00000000;
    mask[W_KNIGHT] = 0b00000001'00000001'00000001'00000001'00000001'00000001'00000001'00000001;
    mask[B_KNIGHT] = 0b00000001'00000001'00000001'00000001'00000001'00000001'00000001'00000001;
    mask[W_BISHOP] = 0b11111110'00000000'11111110'00000000'11111110'00000000'11111110'00000000;
    mask[B_BISHOP] = 0b11111110'00000000'11111110'00000000'11111110'00000000'11111110'00000000;
    mask[W_ROOK]   = 0b00000000'11111110'00000000'11111110'00000000'11111110'00000000'11111110;
    mask[B_ROOK]   = 0b00000000'11111110'00000000'11111110'00000000'11111110'00000000'11111110;
    mask[W_QUEEN]  = 0b11111110'11111110'11111110'11111110'11111110'11111110'11111110'11111110;
    mask[B_QUEEN]  = 0b11111110'11111110'11111110'11111110'11111110'11111110'11111110'11111110;
    mask[W_KING]   = 0;  // excluded
    mask[B_KING]   = 0;  // excluded
    return mask;
}();

constexpr auto SliderMask = [] {
    // PBIT_KING removed due to no king threats
    constexpr auto ORTH = PBIT_QUEEN | PBIT_ROOK;
    constexpr auto DIAG = PBIT_QUEEN | PBIT_BISHOP;

    return std::array<PieceBit, 64>{
      PBIT_NONE, ORTH, ORTH, ORTH, ORTH, ORTH, ORTH, ORTH,  // N
      PBIT_NONE, DIAG, DIAG, DIAG, DIAG, DIAG, DIAG, DIAG,  // NE
      PBIT_NONE, ORTH, ORTH, ORTH, ORTH, ORTH, ORTH, ORTH,  // E
      PBIT_NONE, DIAG, DIAG, DIAG, DIAG, DIAG, DIAG, DIAG,  // SE
      PBIT_NONE, ORTH, ORTH, ORTH, ORTH, ORTH, ORTH, ORTH,  // S
      PBIT_NONE, DIAG, DIAG, DIAG, DIAG, DIAG, DIAG, DIAG,  // SW
      PBIT_NONE, ORTH, ORTH, ORTH, ORTH, ORTH, ORTH, ORTH,  // W
      PBIT_NONE, DIAG, DIAG, DIAG, DIAG, DIAG, DIAG, DIAG,  // NW
    };
}();

constexpr auto OutgoingInclusions = [] {
    // Indexed by attacker
    std::array<PieceBit, 16> lut{};
    lut[W_PAWN]   = PBIT_KNIGHT | PBIT_ROOK;
    lut[B_PAWN]   = PBIT_KNIGHT | PBIT_ROOK;
    lut[W_KNIGHT] = PBIT_PAWN | PBIT_KNIGHT | PBIT_BISHOP | PBIT_ROOK | PBIT_QUEEN;
    lut[B_KNIGHT] = PBIT_PAWN | PBIT_KNIGHT | PBIT_BISHOP | PBIT_ROOK | PBIT_QUEEN;
    lut[W_BISHOP] = PBIT_PAWN | PBIT_KNIGHT | PBIT_BISHOP | PBIT_ROOK;
    lut[B_BISHOP] = PBIT_PAWN | PBIT_KNIGHT | PBIT_BISHOP | PBIT_ROOK;
    lut[W_ROOK]   = PBIT_PAWN | PBIT_KNIGHT | PBIT_BISHOP | PBIT_ROOK;
    lut[B_ROOK]   = PBIT_PAWN | PBIT_KNIGHT | PBIT_BISHOP | PBIT_ROOK;
    lut[W_QUEEN]  = PBIT_PAWN | PBIT_KNIGHT | PBIT_BISHOP | PBIT_ROOK | PBIT_QUEEN;
    lut[B_QUEEN]  = PBIT_PAWN | PBIT_KNIGHT | PBIT_BISHOP | PBIT_ROOK | PBIT_QUEEN;
    lut[W_KING]   = PBIT_NONE;
    lut[B_KING]   = PBIT_NONE;
    return lut;
}();

constexpr auto IncomingInclusions = [] {
    // Indexed by victim
    std::array<PieceBit, 16> lut{};
    lut[W_PAWN]   = PBIT_KNIGHT | PBIT_BISHOP | PBIT_ROOK | PBIT_QUEEN;
    lut[B_PAWN]   = PBIT_KNIGHT | PBIT_BISHOP | PBIT_ROOK | PBIT_QUEEN;
    lut[W_KNIGHT] = PBIT_PAWN | PBIT_KNIGHT | PBIT_BISHOP | PBIT_ROOK | PBIT_QUEEN;
    lut[B_KNIGHT] = PBIT_PAWN | PBIT_KNIGHT | PBIT_BISHOP | PBIT_ROOK | PBIT_QUEEN;
    lut[W_BISHOP] = PBIT_KNIGHT | PBIT_BISHOP | PBIT_ROOK | PBIT_QUEEN;
    lut[B_BISHOP] = PBIT_KNIGHT | PBIT_BISHOP | PBIT_ROOK | PBIT_QUEEN;
    lut[W_ROOK]   = PBIT_PAWN | PBIT_KNIGHT | PBIT_BISHOP | PBIT_ROOK | PBIT_QUEEN;
    lut[B_ROOK]   = PBIT_PAWN | PBIT_KNIGHT | PBIT_BISHOP | PBIT_ROOK | PBIT_QUEEN;
    lut[W_QUEEN]  = PBIT_KNIGHT | PBIT_QUEEN;
    lut[B_QUEEN]  = PBIT_KNIGHT | PBIT_QUEEN;
    lut[W_KING]   = PBIT_NONE;
    lut[B_KING]   = PBIT_NONE;
    return lut;
}();

inline u64 ray_flip(u64 br) { return (br << 32) | (br >> 32); }
inline u64 ray_fill(u64 br) {
    br = (br + 0x7E7E7E7E7E7E7E7EULL) & 0x8080808080808080ULL;
    return br - (br >> 7);
}

#if defined(USE_AVX512ICL)

using Vec = __m512i;

inline Vec  load(const void* ptr) { return _mm512_loadu_epi8(ptr); }
inline void store(void* ptr, Vec v) { return _mm512_storeu_si512(ptr, v); }

inline Vec set_square(Vec mb, Square s, Piece pc) {
    return _mm512_mask_blend_epi8(square_bb(s), mb, _mm512_set1_epi8(pc));
}

inline Vec set1(u8 x) { return _mm512_set1_epi8(x); }

inline u64 non_zero(Vec v) { return _mm512_test_epi8_mask(v, v); }
inline u64 exclusion_mask(Vec squares, Square s) {
    return _mm512_cmpneq_epi8_mask(squares, set1(s));
}

#elif defined(USE_AVX2)

    #if defined(__GNUC__)
        #pragma GCC diagnostic push
        #pragma GCC diagnostic ignored "-Wignored-attributes"
    #endif

using Vec = std::array<__m256i, 2>;

    #if defined(__GNUC__)
        #pragma GCC diagnostic pop
    #endif

inline const auto iota = [] {
    return Vec{_mm256_set_epi8(31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15,
                               14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
               _mm256_set_epi8(63, 62, 61, 60, 59, 58, 57, 56, 55, 54, 53, 52, 51, 50, 49, 48, 47,
                               46, 45, 44, 43, 42, 41, 40, 39, 38, 37, 36, 35, 34, 33, 32)};
}();

inline Vec load(const void* ptr) {
    return {
      _mm256_loadu_si256(static_cast<const __m256i*>(ptr) + 0),
      _mm256_loadu_si256(static_cast<const __m256i*>(ptr) + 1),
    };
}

inline void store(void* ptr, Vec v) {
    _mm256_storeu_si256(static_cast<__m256i*>(ptr) + 0, v[0]);
    _mm256_storeu_si256(static_cast<__m256i*>(ptr) + 1, v[1]);
}

inline Vec set_square(Vec mb, Square s, Piece pc) {
    const auto sv  = _mm256_set1_epi8(s);
    const auto pcv = _mm256_set1_epi8(pc);
    return {
      _mm256_blendv_epi8(mb[0], pcv, _mm256_cmpeq_epi8(sv, iota[0])),
      _mm256_blendv_epi8(mb[1], pcv, _mm256_cmpeq_epi8(sv, iota[1])),
    };
}

inline u64 to_mask(Vec v) {
    return static_cast<u32>(_mm256_movemask_epi8(v[0]))
         | (static_cast<u64>(_mm256_movemask_epi8(v[1])) << 32);
}
inline u64 non_zero(Vec v) {
    return ~to_mask({
      _mm256_cmpeq_epi8(v[0], _mm256_setzero_si256()),
      _mm256_cmpeq_epi8(v[1], _mm256_setzero_si256()),
    });
}

inline Vec set1(u8 x) { return {_mm256_set1_epi8(x), _mm256_set1_epi8(x)}; }
inline Vec operator&(Vec x, Vec y) {
    return {_mm256_and_si256(x[0], y[0]), _mm256_and_si256(x[1], y[1])};
}

inline u64 exclusion_mask(Vec squares, Square s) {
    return ~to_mask({
      _mm256_cmpeq_epi8(squares[0], _mm256_set1_epi8(s)),
      _mm256_cmpeq_epi8(squares[1], _mm256_set1_epi8(s)),
    });
}

#endif

#ifdef USE_AVX2

inline u64 non_king(Vec v) { return non_zero(v & set1(~Geometry::PBIT_KING)); }

inline Vec rayspace_permutation_for(Square s) { return load(Permuations[s].data()); }

inline Vec permute_board(Vec squares, Vec board) {
    #ifdef USE_AVX512ICL
    return _mm512_permutexvar_epi8(squares, board);
    #else
    const auto halfSwizzler = [](__m256i bytes0, __m256i bytes1, __m256i idxs) {
        const auto mask0 = _mm256_slli_epi64(idxs, 2);
        const auto mask1 = _mm256_slli_epi64(idxs, 3);

        const auto lolo0 =
          _mm256_shuffle_epi8(_mm256_permute2x128_si256(bytes0, bytes0, 0x00), idxs);
        const auto hihi0 =
          _mm256_shuffle_epi8(_mm256_permute2x128_si256(bytes0, bytes0, 0x11), idxs);
        const auto x = _mm256_blendv_epi8(lolo0, hihi0, mask1);

        const auto lolo1 =
          _mm256_shuffle_epi8(_mm256_permute2x128_si256(bytes1, bytes1, 0x00), idxs);
        const auto hihi1 =
          _mm256_shuffle_epi8(_mm256_permute2x128_si256(bytes1, bytes1, 0x11), idxs);
        const auto y = _mm256_blendv_epi8(lolo1, hihi1, mask1);

        return _mm256_blendv_epi8(x, y, mask0);
    };
    return {
      halfSwizzler(board[0], board[1], squares[0]),
      halfSwizzler(board[0], board[1], squares[1]),
    };
    #endif
}

inline Vec permute_board(Vec squares, const std::array<Piece, SQUARE_NB>& board) {
    return permute_board(squares, load(board.data()));
}

inline Vec convert_pieces_to_pbit(Vec squares, Vec pieces) {
    const auto lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(PieceToPieceBit.data()));
    #ifdef USE_AVX512ICL
    const u64 valid = _mm512_cmpneq_epi8_mask(squares, set1(SQ_NONE));
    return _mm512_maskz_shuffle_epi8(valid, _mm512_broadcast_i32x4(lut), pieces);
    #else
    const Vec invalid = {
      _mm256_cmpeq_epi8(squares[0], _mm256_set1_epi8(SQ_NONE)),
      _mm256_cmpeq_epi8(squares[1], _mm256_set1_epi8(SQ_NONE)),
    };
    return {
      _mm256_andnot_si256(invalid[0],
                          _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(lut), pieces[0])),
      _mm256_andnot_si256(invalid[1],
                          _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(lut), pieces[1])),
    };
    #endif
}

inline u64 find_closest(Vec pbit) {
    const u64 occupied = non_zero(pbit);
    const u64 o        = occupied | 0x8181818181818181ULL;
    return (o ^ (o - 0x0303030303030303ULL)) & occupied;
}

inline u64 outgoing_threats(Piece pc, Vec pbit, u64 closest) {
    return OutgoingThreatsMask[pc] & non_zero(pbit & set1(OutgoingInclusions[pc])) & closest;
}

inline u64 incoming_threats(Piece pc, Vec pbit, u64 closest) {
    return non_zero(pbit & load(IncomingThreatsMask.data()) & set1(IncomingInclusions[pc]))
         & closest;
}

inline u64 find_sliders(Vec pbit, u64 closest) {
    return non_zero(pbit & load(SliderMask.data())) & closest;
}

#endif

}
}

#endif
