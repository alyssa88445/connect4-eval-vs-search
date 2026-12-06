/*
 * Exact Connect 4 solver (win / draw / loss) used as ground truth.
 *
 * Reads one position per line from stdin, written in 1-indexed column notation
 * ("4453" = columns played in order; same notation as Pascal Pons's benchmark files).
 * For each line prints 7 values, one per column 1..7, from the point of view of the
 * player to move:   1 = that move wins   0 = draws   -1 = loses   x = column full / bad input
 *
 * Method: negamax + alpha-beta, bitboards, transposition table with lower/upper bounds,
 * forced-move / losing-move pruning and threat-count move ordering.
 *
 * Build:  cc -O2 -o solver/c4solve solver/c4solve.c
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define W 7
#define H 6
#define H1 (H + 1)
#define CELLS (W * H)

typedef uint64_t u64;

static u64 BOTTOM_ALL, BOARD;
static u64 bottom_col[W], top_col[W], col_mask[W];
static const int ORDER[W] = {3, 2, 4, 1, 5, 0, 6};   /* center first */

typedef struct { u64 cur, mask; int moves; } Pos;

static inline int popcount(u64 x) { return __builtin_popcountll(x); }

static void init_masks(void) {
    BOTTOM_ALL = 0; BOARD = 0;
    for (int c = 0; c < W; c++) {
        bottom_col[c] = 1ULL << (c * H1);
        top_col[c] = 1ULL << (H - 1 + c * H1);
        col_mask[c] = ((1ULL << H) - 1) << (c * H1);
        BOTTOM_ALL |= bottom_col[c];
        BOARD |= col_mask[c];
    }
}

/* cells where `p` would complete four in a row (empty cells only) */
static u64 winning_cells(u64 p, u64 mask) {
    u64 r = (p << 1) & (p << 2) & (p << 3);                       /* vertical */
    u64 q = (p << H1) & (p << 2 * H1);                            /* horizontal */
    r |= q & (p << 3 * H1);
    r |= q & (p >> H1);
    q = (p >> H1) & (p >> 2 * H1);
    r |= q & (p << H1);
    r |= q & (p >> 3 * H1);
    q = (p << H) & (p << 2 * H);                                  /* diagonal \ */
    r |= q & (p << 3 * H);
    r |= q & (p >> H);
    q = (p >> H) & (p >> 2 * H);
    r |= q & (p << H);
    r |= q & (p >> 3 * H);
    q = (p << (H + 2)) & (p << 2 * (H + 2));                      /* diagonal / */
    r |= q & (p << 3 * (H + 2));
    r |= q & (p >> (H + 2));
    q = (p >> (H + 2)) & (p >> 2 * (H + 2));
    r |= q & (p << (H + 2));
    r |= q & (p >> 3 * (H + 2));
    return r & (BOARD ^ mask);
}

static inline u64 playable(const Pos *P) { return (P->mask + BOTTOM_ALL) & BOARD; }

static inline Pos play(const Pos *P, u64 move) {
    Pos Q;
    Q.cur = P->cur ^ P->mask;       /* the opponent becomes the player to move */
    Q.mask = P->mask | move;
    Q.moves = P->moves + 1;
    return Q;
}

/* moves that do not lose immediately; 0 if every move loses */
static u64 non_losing_moves(const Pos *P) {
    u64 possible = playable(P);
    u64 opp_win = winning_cells(P->cur ^ P->mask, P->mask);
    u64 forced = possible & opp_win;
    if (forced) {
        if (forced & (forced - 1)) return 0;          /* two threats: cannot block both */
        possible = forced;
    }
    return possible & ~(opp_win >> 1);                /* never play under an opponent win cell */
}

/* ---- transposition table: bounds on the value in [-1, 1] ---- */
typedef struct { u64 key; int8_t lo, hi; } Entry;
#define TT_BITS 23
static Entry *TT;
static unsigned long long nodes;

static inline Entry *tt_slot(u64 key) { return &TT[(key * 0x9E3779B97F4A7C15ULL) >> (64 - TT_BITS)]; }

static int solve(const Pos *P, int alpha, int beta) {
    nodes++;
    if (P->moves == CELLS) return 0;
    if (winning_cells(P->cur, P->mask) & playable(P)) return 1;   /* win on the spot */
    u64 moves = non_losing_moves(P);
    if (!moves) return -1;
    if (P->moves == CELLS - 1) return 0;                          /* last cell, no win */

    u64 key = P->cur + P->mask;
    Entry *e = tt_slot(key);
    int lo = -1, hi = 1;
    if (e->key == key) { lo = e->lo; hi = e->hi; }
    if (lo >= beta) return lo;
    if (hi <= alpha) return hi;
    if (lo > alpha) alpha = lo;
    if (hi < beta) beta = hi;
    if (alpha >= beta) return alpha;

    /* order candidate moves: more threats created first, center breaks ties */
    u64 cand[W]; int score[W]; int n = 0;
    for (int i = 0; i < W; i++) {
        u64 m = moves & col_mask[ORDER[i]];
        if (!m) continue;
        int s = popcount(winning_cells(P->cur | m, P->mask));
        int j = n++;
        while (j > 0 && score[j - 1] < s) { cand[j] = cand[j - 1]; score[j] = score[j - 1]; j--; }
        cand[j] = m; score[j] = s;
    }

    int a0 = alpha, best = -2;
    for (int i = 0; i < n; i++) {
        Pos Q = play(P, cand[i]);
        int v = -solve(&Q, -beta, -alpha);
        if (v > best) best = v;
        if (best > alpha) alpha = best;
        if (alpha >= beta) break;
    }
    int nlo = lo, nhi = hi;
    if (best <= a0) nhi = best;
    else if (best >= beta) nlo = best;
    else { nlo = best; nhi = best; }
    if (e->key != key) { e->key = key; e->lo = -1; e->hi = 1; }
    if (nlo > e->lo) e->lo = nlo;
    if (nhi < e->hi) e->hi = nhi;
    return best;
}

int main(int argc, char **argv) {
    int verbose = argc > 1 && strcmp(argv[1], "-v") == 0;
    init_masks();
    TT = calloc((size_t)1 << TT_BITS, sizeof(Entry));
    if (!TT) { fprintf(stderr, "out of memory\n"); return 1; }
    char line[256];
    while (fgets(line, sizeof line, stdin)) {
        Pos P = {0, 0, 0};
        int ok = 1;
        for (char *s = line; *s && *s != '\n' && *s != '\r'; s++) {
            int c = *s - '1';
            if (c < 0 || c >= W || (P.mask & top_col[c])) { ok = 0; break; }
            if (winning_cells(P.cur, P.mask) & playable(&P) & col_mask[c]) { ok = 0; break; } /* that move would end the game */
            P = play(&P, (P.mask + bottom_col[c]) & col_mask[c]);
        }
        if (!ok || P.moves == CELLS) { puts("x x x x x x x"); fflush(stdout); continue; }
        unsigned long long n0 = nodes;
        u64 win_now = winning_cells(P.cur, P.mask);
        for (int c = 0; c < W; c++) {
            if (P.mask & top_col[c]) { printf("x"); }
            else {
                u64 m = (P.mask + bottom_col[c]) & col_mask[c];
                if (m & win_now) printf("1");
                else {
                    Pos Q = play(&P, m);
                    printf("%d", -solve(&Q, -1, 1));
                }
            }
            printf(c < W - 1 ? " " : "\n");
        }
        if (verbose) fprintf(stderr, "nodes %llu\n", nodes - n0);
        fflush(stdout);
    }
    return 0;
}
