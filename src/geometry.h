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

#ifdef USE_AVX512ICL

    #define HAS_GEOMETRY 1

using vec = __m512i;

inline u64 non_zero(vec v) { return _mm512_test_epi8_mask(v, v); }
inline u64 non_king(vec v) {
    return non_zero(_mm512_and_si512(v, _mm512_set1_epi8(~Geometry::PBIT_KING)));
}

inline vec rayspace_permutation_for(Square s) { return _mm512_loadu_epi8(Permuations[s].data()); }

inline vec permute_board(vec squares, vec board) { return _mm512_permutexvar_epi8(squares, board); }

inline vec permute_board(vec squares, const std::array<Piece, SQUARE_NB>& board) {
    return permute_board(squares, _mm512_loadu_epi8(board.data()));
}

inline u64 exclusion_mask(vec squares, Square s) {
    return _mm512_cmpneq_epi8_mask(squares, _mm512_set1_epi8(s));
}

inline vec convert_pieces_to_pbit(vec squares, vec pieces) {
    const u64 valid = _mm512_cmpneq_epi8_mask(squares, _mm512_set1_epi8(SQ_NONE));
    return _mm512_maskz_shuffle_epi8(
      valid, _mm512_broadcast_i32x4(_mm_loadu_epi8(PieceToPieceBit.data())), pieces);
}

inline u64 find_closest(vec pbit) {
    const u64 occupied = non_zero(pbit);
    const u64 o        = occupied | 0x8181818181818181ULL;
    return (o ^ (o - 0x0303030303030303ULL)) & occupied;
}

inline u64 outgoing_threats(Piece pc, vec pbit, u64 closest) {
    return OutgoingThreatsMask[pc]
         & non_zero(_mm512_and_si512(pbit, _mm512_set1_epi8(OutgoingInclusions[pc]))) & closest;
}

inline u64 incoming_threats(Piece pc, vec pbit, u64 closest) {
    return non_zero(
             _mm512_and_si512(_mm512_and_si512(pbit, _mm512_loadu_epi8(IncomingThreatsMask.data())),
                              _mm512_set1_epi8(IncomingInclusions[pc])))
         & closest;
}

inline u64 find_sliders(vec pbit, u64 closest) {
    return non_zero(_mm512_and_si512(pbit, _mm512_loadu_epi8(SliderMask.data()))) & closest;
}

#endif

#ifdef USE_NEON

    #define HAS_GEOMETRY 1

using vec = uint8x16x4_t;

inline u64 to_mask(vec v) {
    const uint8x16_t mask{0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
                          0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80};
    const auto       v = vpaddq_u8(vpaddq_u8(raw.val[0] & mask, raw.val[1] & mask),
                                   vpaddq_u8(raw.val[2] & mask, raw.val[3] & mask));
    return vgetq_lane_u64(vreinterpretq_u64_u8(vpaddq_u8(v, v)), 0);
}
inline vec set1(u8 x) {
    const uint8x16_t vx = vdupq_n_u8(x);
    return {{vx, vx, vx, vx}};
}

inline u64 non_zero(vec v) {
    return to_mask({{
      vtstq_u8(v.val[0], v.val[0]),
      vtstq_u8(v.val[1], v.val[1]),
      vtstq_u8(v.val[2], v.val[2]),
      vtstq_u8(v.val[3], v.val[3]),
    }});
}
inline u64 non_king(vec v) { return non_zero(v & set1(~Geometry::PBIT_KING)); }

inline vec rayspace_permutation_for(Square s) {
    return vld1q_u8_x4(reinterpret_cast<const u8*>(Permuations[s].data()));
}

inline vec permute_board(vec squares, vec board) {
    return {{
      vqtbl4q_u8(board, squares.val[0]),
      vqtbl4q_u8(board, squares.val[1]),
      vqtbl4q_u8(board, squares.val[2]),
      vqtbl4q_u8(board, squares.val[3]),
    }};
}

inline vec permute_board(vec squares, const std::array<Piece, SQUARE_NB>& board) {
    return permute_board(squares, vld1q_u8_x4(reinterpret_cast<const u8*>(board.data())));
}

inline u64 exclusion_mask(vec squares, Square s) {
    const vec iota{{{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
                    {16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31},
                    {32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47},
                    {48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63}}};

    const auto ignoreVec = vdupq_n_u8(static_cast<u8>(s));
    return ~to_mask({{
      vceqq_u8(iota.val[0], ignoreVec),
      vceqq_u8(iota.val[1], ignoreVec),
      vceqq_u8(iota.val[2], ignoreVec),
      vceqq_u8(iota.val[3], ignoreVec),
    }});
}

inline vec convert_pieces_to_pbit(vec squares, vec pieces) {
    const auto lut = vld1q_u8(reinterpret_cast<const u8*>(PieceToPieceBit.data()));
    return {{
      vandq_u8(vqtbl1q_u8(lut, pieces.val[0]), vmvnq_u8(vshrq_n_s8(squares.val[0], 6))),
      vandq_u8(vqtbl1q_u8(lut, pieces.val[1]), vmvnq_u8(vshrq_n_s8(squares.val[1], 6))),
      vandq_u8(vqtbl1q_u8(lut, pieces.val[2]), vmvnq_u8(vshrq_n_s8(squares.val[2], 6))),
      vandq_u8(vqtbl1q_u8(lut, pieces.val[3]), vmvnq_u8(vshrq_n_s8(squares.val[3], 6))),
    }};
}

inline u64 find_closest(vec pbit) {
    const u64 occupied = non_zero(pbit);
    const u64 o        = occupied | 0x8181818181818181ULL;
    return (o ^ (o - 0x0303030303030303ULL)) & occupied;
}

inline u64 outgoing_threats(Piece pc, vec pbit, u64 closest) {
    return OutgoingThreatsMask[pc] & non_zero(pbit & set1(OutgoingInclusions[pc])) & closest;
}

inline u64 incoming_threats(Piece pc, vec pbit, u64 closest) {
    return non_zero(pbit & vld1q_u8_x4(reinterpret_cast<const u8*>(IncomingThreatsMask.data()))
                    & set1(IncomingInclusions[pc]))
         & closest;
}

inline u64 find_sliders(vec pbit, u64 closest) {
    return non_zero(pbit & vld1q_u8_x4(reinterpret_cast<const u8*>(SliderMask.data()))) & closest;
}

#endif

}
}

#ifndef HAS_GEOMETRY
    #define HAS_GEOMETRY 0
#endif

#endif
