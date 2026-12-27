/*
 * apu.c — GBA audio (APU) for the gbarecomp runtime.
 *
 * See apu.h for the interface. Integer-only, no float.
 *
 * Sample generation: one stereo int16 output frame per 512 CPU cycles
 * (32768 Hz, the rate SOUNDBIAS selects at reset; SOUNDBIAS writes are
 * latched but the output rate stays fixed). At each output frame the PSG
 * channels advance and the mixer sums them with the FIFOs' held samples per
 * SOUNDCNT_L/H/X. FIFO consumption is not on this grid: each FIFO pops on
 * an overflow of its timer (apu_timer_overflow).
 *
 * PSG timing (GBATEK sound channels 1-4):
 *   - square (ch1/ch2): 131072/(2048-n) Hz, 8 duty steps per period, so one
 *     step every 16*(2048-n) cycles;
 *   - wave (ch3): one 4-bit sample every 8*(2048-n) cycles (2097152/(2048-n)
 *     Hz), high nibble of each wave RAM byte first;
 *   - noise (ch4): 524288 Hz / r / 2^(s+1) with r=0 counted as r=0.5, so one
 *     shift every r*2^(s+6) cycles (2^(s+5) for r=0); shift values 14 and 15
 *     are treated as no clock;
 *   - a 512 Hz frame sequencer clocks length (256 Hz, 64-n ticks for
 *     ch1/2/4, 256-n for ch3), sweep (128 Hz, every `time` ticks) and the
 *     envelope (64 Hz, every `step` ticks; step 0 = no change).
 * The level of the PSG against the FIFOs is not calibrated against
 * hardware.
 *
 * Snapshot: guest-visible state is serialized by apu_snapshot_save/load as
 * little-endian u32/u16 fields in a fixed order (the X-macro lists below),
 * so the bytes do not depend on struct layout. The output ring is not
 * serialized, and neither is the low half of a 32-bit FIFO write
 * (pending_lo): it lives only between the two hook calls of one 32-bit
 * store.
 */

#include "gba/apu.h"
#include <string.h>

/* ---- constants ---------------------------------------------------------- */

#define APU_CYCLES_PER_SAMPLE 512u   /* 2^24 Hz / 32768 Hz */
#define SEQ_CYCLES       32768u      /* 2^24 Hz / 512 Hz frame sequencer */
#define FIFO_ENTRIES     8           /* 8 x 32-bit words = 32 samples */
#define WAVE_BANK_BYTES  16          /* one wave RAM bank: 32 x 4-bit */
#define RING_FRAMES      4096        /* output ring, stereo frames, drop-oldest */

/* ---- state -------------------------------------------------------------- */

/* Every PsgCh field is a u32 and is serialized; keep the list in step. */
#define PSG_FIELDS(X) \
    X(freq)        /* 11-bit frequency */                                    \
    X(timer)       /* cycles toward the next waveform step */                \
    X(pos)         /* duty step 0..7, or wave sample index 0..63 */          \
    X(length)      /* length ticks left */                                   \
    X(length_on)   /* CNT_X bit 14: stop when the length expires */          \
    X(duty)        /* duty select 0..3 (ch1/ch2) */                          \
    X(env_vol)     /* current envelope volume 0..15 */                       \
    X(env_init)    /* initial volume (bits 12-15) */                         \
    X(env_up)      /* bit 11: 1 = increase */                                \
    X(env_step)    /* bits 8-10: step time in 64 Hz ticks, 0 = off */        \
    X(env_timer)   /* 64 Hz ticks toward the next envelope step */           \
    X(sweep_shift) /* ch1 SOUND1CNT_L bits 0-2 */                            \
    X(sweep_down)  /* ch1 bit 3: 1 = decrease */                             \
    X(sweep_time)  /* ch1 bits 4-6: in 128 Hz ticks, 0 = off */              \
    X(sweep_timer) /* ch1 128 Hz ticks toward the next sweep step */         \
    X(sweep_freq)  /* ch1 frequency the sweep works from */                  \
    X(noise_r)     /* ch4 dividing ratio r (bits 0-2) */                     \
    X(noise_7bit)  /* ch4 bit 3: 7-bit counter */                            \
    X(noise_s)     /* ch4 shift clock frequency s (bits 4-7) */              \
    X(lfsr)        /* ch4 counter */                                         \
    X(noise_out)   /* ch4 output: carry of the last shift */                 \
    X(active)      /* channel sounding */

typedef struct {
#define DECL(f) u32 f;
    PSG_FIELDS(DECL)
#undef DECL
} PsgCh;

/* Fifo fields after data[] (all u32, all serialized except pending_lo). */
#define FIFO_FIELDS(X) \
    X(wr) X(rd)        /* ring cursors (word indices, 0..7) */               \
    X(level)           /* words stored (0..8) */                             \
    X(shift)           /* word being consumed, low byte first */             \
    X(shift_remaining) /* bytes left in `shift` (0..4) */                    \
    X(hold)            /* byte output until the next overflow (int8) */    \
    X(dma_source)      /* DMA channel linked as the refill source, 0 = none */

typedef struct {
    u32 data[FIFO_ENTRIES];
#define DECL(f) u32 f;
    FIFO_FIELDS(DECL)
#undef DECL
    u32 pending_lo;    /* low half of a 32-bit write (0xA0 -> 0xA2) */
} Fifo;

typedef struct {
    PsgCh  ch[4];
    Fifo   fa, fb;
    u8     wave[2][WAVE_BANK_BYTES];   /* ch3 wave RAM, two banks */
    u16    regs[0x50 / 2];             /* latched 0x60..0xAF, action bits clear */
    u32    sample_acc;                 /* cycles toward the next output frame */
    u32    seq_acc;                    /* cycles toward the next sequencer step */
    u32    seq_step;                   /* frame sequencer step 0..7 */
} ApuState;

#define REG(off) apu.regs[((off) - 0x60) >> 1]

#define ONE(f) + 4u
#define APU_SNAP_CALC \
    (2u * (FIFO_ENTRIES * 4u FIFO_FIELDS(ONE)) + \
     4u * (0u PSG_FIELDS(ONE)) + \
     2u * WAVE_BANK_BYTES + (0x50u / 2u) * 2u + 3u * 4u)

static ApuState apu;

/* Output ring: interleaved stereo int16, drop-oldest. */
static s16 ring[RING_FRAMES * 2];
static u32 ring_wr, ring_rd, ring_count;

/* ---- helpers ------------------------------------------------------------ */

static s32 clamp_s16(s32 v) {
    if (v > 32767) return 32767;
    if (v < -32768) return -32768;
    return v;
}

/* FIFO reset (SOUNDCNT_H bits 11/15) clears the queue; the word being
 * shifted out and the held sample stay, as in mGBA. */
static void fifo_reset(Fifo* f) {
    f->wr = f->rd = f->level = 0;
}

/* A write to a full FIFO is dropped. */
static void fifo_push_word(Fifo* f, u32 word) {
    if (f->level == FIFO_ENTRIES) return;
    f->data[f->wr] = word;
    f->wr = (f->wr + 1) & (FIFO_ENTRIES - 1);
    f->level++;
}

/* ---- PSG ---------------------------------------------------------------- */

/* Duty patterns for 12.5/25/50/75 %. */
static const u8 duty_table[4][8] = {
    { 0,0,0,0,0,0,0,1 },
    { 1,0,0,0,0,0,0,1 },
    { 1,0,0,0,0,1,1,1 },
    { 0,1,1,1,1,1,1,0 },
};

/* Cycles per waveform step, 0 = the channel is not clocked. */
static u32 psg_period(const PsgCh* c, int i) {
    if (i == 3) {
        if (c->noise_s >= 14) return 0;
        return c->noise_r ? (c->noise_r << (c->noise_s + 6)) : (1u << (c->noise_s + 5));
    }
    return (i == 2 ? 8u : 16u) * (2048u - (c->freq & 0x7FF));
}

static void psg_clock(PsgCh* c, int i, u32 cycles) {
    u32 period = psg_period(c, i);
    if (!c->active || !period) return;
    c->timer += cycles;
    while (c->timer >= period) {
        c->timer -= period;
        if (i == 3) {
            /* GBATEK: X = X SHR 1; carry -> out high, X ^= 6000h (60h) */
            u32 carry = c->lfsr & 1;
            c->lfsr >>= 1;
            if (carry) c->lfsr ^= c->noise_7bit ? 0x60u : 0x6000u;
            c->noise_out = carry;
        } else if (i == 2) {
            u32 len = (REG(0x70) & 0x20) ? 64u : 32u;   /* bit 5: two banks */
            c->pos = (c->pos + 1) % len;
        } else {
            c->pos = (c->pos + 1) & 7;
        }
    }
}

static void psg_length_tick(PsgCh* c) {
    if (c->length_on && c->length && --c->length == 0) c->active = 0;
}

static void psg_env_tick(PsgCh* c) {
    if (!c->env_step || ++c->env_timer < c->env_step) return;
    c->env_timer = 0;
    if (c->env_up) { if (c->env_vol < 15) c->env_vol++; }
    else           { if (c->env_vol > 0)  c->env_vol--; }
}

static u32 sweep_next(const PsgCh* c) {
    u32 d = c->sweep_freq >> c->sweep_shift;
    return c->sweep_down ? c->sweep_freq - d : c->sweep_freq + d;
}

static void psg_sweep_tick(PsgCh* c) {
    if (!c->sweep_time || ++c->sweep_timer < c->sweep_time) return;
    c->sweep_timer = 0;
    u32 nf = sweep_next(c);
    if (nf > 2047) { c->active = 0; return; }
    if (c->sweep_shift) c->sweep_freq = c->freq = nf;
}

static void seq_tick(void) {
    u32 s = apu.seq_step;
    if ((s & 1) == 0)
        for (int i = 0; i < 4; i++) psg_length_tick(&apu.ch[i]);
    if (s == 2 || s == 6) psg_sweep_tick(&apu.ch[0]);
    if (s == 7)
        for (int i = 0; i < 4; i++) if (i != 2) psg_env_tick(&apu.ch[i]);
    apu.seq_step = (s + 1) & 7;
}

/* Signed channel output, -15..15. */
static s32 psg_sample(int i) {
    const PsgCh* c = &apu.ch[i];
    if (!c->active) return 0;
    if (i == 2) {
        u16 l = REG(0x70), h = REG(0x72);
        if (!(l & 0x80)) return 0;
        u32 bank = ((l >> 6) & 1) ^ (c->pos >> 5);   /* 64-sample mode: then the other */
        u8 byte = apu.wave[bank][(c->pos & 31) >> 1];
        s32 v = (s32)((c->pos & 1) ? (byte & 0xF) : (byte >> 4)) * 2 - 15;
        if (h & 0x8000) return v * 3 / 4;            /* bit 15: force 75 % */
        switch ((h >> 13) & 3) {                     /* 0 mute, 100, 50, 25 % */
        case 0: return 0;
        case 1: return v;
        case 2: return v / 2;
        default: return v / 4;
        }
    }
    s32 vol = (s32)c->env_vol;
    if (i == 3) return c->noise_out ? vol : -vol;
    return duty_table[c->duty][c->pos] ? vol : -vol;
}

static void psg_trigger(int i) {
    PsgCh* c = &apu.ch[i];
    c->active = 1;
    c->timer = 0;
    c->pos = 0;
    if (!c->length) c->length = (i == 2) ? 256u : 64u;
    c->env_vol = c->env_init;
    c->env_timer = 0;
    if (i == 3) c->lfsr = c->noise_7bit ? 0x40u : 0x4000u;
    if (i == 0) {
        c->sweep_freq = c->freq;
        c->sweep_timer = 0;
        if (c->sweep_shift && sweep_next(c) > 2047) c->active = 0;
    }
}

/* Length/duty/envelope halfword: SOUND1CNT_H, SOUND2CNT_L, SOUND4CNT_L. */
static void psg_write_env(PsgCh* c, u16 v, u16 mask) {
    if (mask & 0x00FF) {
        c->length = 64u - (v & 0x3F);
        c->duty = (v >> 6) & 3;
    }
    c->env_step = (v >> 8) & 7;
    c->env_up = (v >> 11) & 1;
    c->env_init = (v >> 12) & 0xF;
}

/* ---- register writes ---------------------------------------------------- */

/* GBATEK: while SOUNDCNT_X bit 7 is clear, "all PSG registers at
 * 4000060h..4000081h are reset to zero" (SOUNDCNT_L included). */
static void apu_master_off(void) {
    memset(apu.ch, 0, sizeof(apu.ch));
    for (u32 off = 0x60; off < 0x82; off += 2) REG(off) = 0;
}

/* `v` is the halfword at `reg` after the write, `mask` the bytes written. */
static void apu_write_reg(u32 reg, u16 v, u16 mask) {
    PsgCh* ch = apu.ch;
    switch (reg) {
    case 0x60:                                   /* SOUND1CNT_L: sweep */
        ch[0].sweep_shift = v & 7;
        ch[0].sweep_down = (v >> 3) & 1;
        ch[0].sweep_time = (v >> 4) & 7;
        break;
    case 0x62: psg_write_env(&ch[0], v, mask); break;   /* SOUND1CNT_H */
    case 0x68: psg_write_env(&ch[1], v, mask); break;   /* SOUND2CNT_L */
    case 0x78: psg_write_env(&ch[3], v, mask); break;   /* SOUND4CNT_L */
    case 0x64: case 0x6C: case 0x74: {           /* SOUND1/2/3 frequency/control */
        int i = reg == 0x64 ? 0 : (reg == 0x6C ? 1 : 2);
        ch[i].freq = v & 0x7FF;
        ch[i].length_on = (v >> 14) & 1;
        if ((mask & 0xFF00) && (v & 0x8000)) psg_trigger(i);
        break;
    }
    case 0x70:                                   /* SOUND3CNT_L */
        if (!(v & 0x80)) ch[2].active = 0;
        break;
    case 0x72:                                   /* SOUND3CNT_H: length, volume */
        if (mask & 0x00FF) ch[2].length = 256u - (v & 0xFF);
        break;
    case 0x7C:                                   /* SOUND4CNT_H */
        ch[3].noise_r = v & 7;
        ch[3].noise_7bit = (v >> 3) & 1;
        ch[3].noise_s = (v >> 4) & 0xF;
        ch[3].length_on = (v >> 14) & 1;
        if ((mask & 0xFF00) && (v & 0x8000)) psg_trigger(3);
        break;
    case 0x82:                                   /* SOUNDCNT_H */
        if ((mask & 0xFF00) && (v & 0x0800)) fifo_reset(&apu.fa);
        if ((mask & 0xFF00) && (v & 0x8000)) fifo_reset(&apu.fb);
        break;
    case 0x84:                                   /* SOUNDCNT_X */
        if (!(v & 0x80)) apu_master_off();
        break;
    default:
        break;
    }
}

/* Bits that act on a write and are not kept in the latch: PSG start
 * (bit 15 of the three CNT_X registers and SOUND4CNT_H) and the FIFO
 * resets. */
static u16 action_bits(u32 reg) {
    switch (reg) {
    case 0x64: case 0x6C: case 0x74: case 0x7C: return 0x8000;
    case 0x82: return 0x8800;
    default: return 0;
    }
}

void apu_write(u32 offset, u32 value, int size) {
    /* FIFO data: 0xA0/0xA2 = A, 0xA4/0xA6 = B. The runtime hands a 32-bit
     * store to the hook as two calls (offset, value, 4) then (offset+2,
     * value>>16, 4): the low half is latched and the high half pushes the
     * pair as one word, data 0 in the low byte. A halfword or byte write
     * is pushed as a word of its own with the other bytes zero; that is
     * an approximation. */
    if (offset >= 0xA0 && offset <= 0xA7) {
        Fifo* f = (offset < 0xA4) ? &apu.fa : &apu.fb;
        int is_hi = (offset & 0x02) != 0;
        if (size >= 4) {
            if (!is_hi) f->pending_lo = value & 0xFFFF;
            else fifo_push_word(f, ((value << 16) & 0xFFFF0000u) | f->pending_lo);
        } else {
            u32 shift = (offset & 3) * 8;
            fifo_push_word(f, (value & (size == 1 ? 0xFFu : 0xFFFFu)) << shift);
        }
        return;
    }
    if (offset < 0x60 || offset > 0x9F) return;

    u32 reg = offset & ~1u;
    u16 mask, v;
    if (size == 1) {
        mask = (offset & 1) ? 0xFF00 : 0x00FF;
        v = (u16)((offset & 1) ? (value & 0xFF) << 8 : (value & 0xFF));
    } else {
        mask = 0xFFFF;
        v = (u16)value;
    }

    if (reg >= 0x90) {                           /* wave RAM: the bank not played */
        u8* bank = apu.wave[((REG(0x70) >> 6) & 1) ^ 1];
        u32 i = reg - 0x90;
        if (mask & 0x00FF) bank[i] = (u8)v;
        if (mask & 0xFF00) bank[i + 1] = (u8)(v >> 8);
        return;
    }
    u16 nv = (u16)((REG(reg) & ~mask) | (v & mask));
    REG(reg) = (u16)(nv & ~action_bits(reg));
    apu_write_reg(reg, nv, mask);
}

/* ---- timer-driven consumption ------------------------------------------- */

int apu_fifo_tracks_timer(int fifo, int timer) {
    u16 h = REG(0x82);
    u32 sel = fifo ? ((h >> 14) & 1u) : ((h >> 10) & 1u);
    return sel == (u32)timer;
}

void apu_timer_overflow(int timer) {
    for (int c = 0; c < 2; c++) {
        if (!apu_fifo_tracks_timer(c, timer)) continue;
        Fifo* f = c ? &apu.fb : &apu.fa;
        /* Pull the next word when the last one is used up, output its low
         * byte, then shift (mGBA's GBAAudioSampleFIFO order). Empty with
         * nothing in flight: the held sample is 0. */
        if (f->shift_remaining == 0 && f->level != 0) {
            f->shift = f->data[f->rd];
            f->rd = (f->rd + 1) & (FIFO_ENTRIES - 1);
            f->level--;
            f->shift_remaining = 4;
        }
        f->hold = f->shift & 0xFFu;
        if (f->shift_remaining != 0) {
            f->shift >>= 8;
            f->shift_remaining--;
        }
    }
}

u32 apu_fifo_level(int fifo) {
    return (fifo ? &apu.fb : &apu.fa)->level;
}
u32 apu_fifo_dma_source(int fifo) {
    return (fifo ? &apu.fb : &apu.fa)->dma_source;
}
void apu_link_dma(int fifo, u32 channel) {
    (fifo ? &apu.fb : &apu.fa)->dma_source = channel;
}

/* ---- output ring -------------------------------------------------------- */

void gba_apu_ring_reset(void) {
    ring_wr = ring_rd = ring_count = 0;
}

static void ring_push(s16 l, s16 r) {
    ring[ring_wr * 2] = l;
    ring[ring_wr * 2 + 1] = r;
    ring_wr = (ring_wr + 1) % RING_FRAMES;
    if (ring_count == RING_FRAMES) ring_rd = (ring_rd + 1) % RING_FRAMES;
    else ring_count++;
}

u32 gba_apu_copy_out(s16* dst, u32 cap) {
    if (!dst || cap == 0 || ring_count == 0) return 0;
    u32 n = cap < ring_count ? cap : ring_count;
    for (u32 i = 0; i < n; i++) {
        u32 src = (ring_rd + i) % RING_FRAMES;
        dst[i * 2]     = ring[src * 2];
        dst[i * 2 + 1] = ring[src * 2 + 1];
    }
    ring_rd = (ring_rd + n) % RING_FRAMES;
    ring_count -= n;
    return n;
}

/* ---- mixer -------------------------------------------------------------- */

static s32 s8_of(u32 b) { return (s32)(b & 0xFF) - (s32)((b & 0x80) << 1); }

/* Levels are in 10-bit output units (a FIFO at 100 % spans -512..508, as
 * mGBA's `sample << 2`), scaled by 64 into int16 and clamped. */
static void apu_emit_sample(void) {
    s32 L = 0, R = 0;
    u16 cl = REG(0x80), chh = REG(0x82);

    if (REG(0x84) & 0x80) {
        s32 pl = 0, pr = 0;
        for (int i = 0; i < 4; i++) {
            s32 v = psg_sample(i);
            if (cl & (1u << (8 + i)))  pr += v;     /* SOUNDCNT_L 8-11: right */
            if (cl & (1u << (12 + i))) pl += v;     /* 12-15: left */
        }
        pr *= (s32)(cl & 7) + 1;                    /* master volume 0-7 */
        pl *= (s32)((cl >> 4) & 7) + 1;
        switch (chh & 3) {                          /* PSG 25/50/100 % */
        case 0: pr /= 4; pl /= 4; break;
        case 1: pr /= 2; pl /= 2; break;
        default: break;
        }
        R += pr; L += pl;

        s32 a = s8_of(apu.fa.hold) * ((chh & 0x4) ? 4 : 2);   /* bit 2: A 100 % */
        s32 b = s8_of(apu.fb.hold) * ((chh & 0x8) ? 4 : 2);   /* bit 3: B 100 % */
        if (chh & 0x0100) R += a;
        if (chh & 0x0200) L += a;
        if (chh & 0x1000) R += b;
        if (chh & 0x2000) L += b;
    }
    ring_push((s16)clamp_s16(L * 64), (s16)clamp_s16(R * 64));
}

void apu_step(u32 cycles) {
    apu.sample_acc += cycles;
    while (apu.sample_acc >= APU_CYCLES_PER_SAMPLE) {
        apu.sample_acc -= APU_CYCLES_PER_SAMPLE;
        apu.seq_acc += APU_CYCLES_PER_SAMPLE;
        if (apu.seq_acc >= SEQ_CYCLES) {
            apu.seq_acc -= SEQ_CYCLES;
            seq_tick();
        }
        for (int i = 0; i < 4; i++) psg_clock(&apu.ch[i], i, APU_CYCLES_PER_SAMPLE);
        apu_emit_sample();
    }
}

/* ---- init --------------------------------------------------------------- */

void apu_init(void) {
    memset(&apu, 0, sizeof(apu));
    gba_apu_ring_reset();
}

/* ---- snapshot ----------------------------------------------------------- */

u32 apu_snapshot_size(void) { return APU_SNAPSHOT_BYTES; }

static void put_u16(u8* p, u16 v) { p[0] = (u8)v; p[1] = (u8)(v >> 8); }
static void put_u32(u8* p, u32 v) {
    p[0] = (u8)v; p[1] = (u8)(v >> 8); p[2] = (u8)(v >> 16); p[3] = (u8)(v >> 24);
}
static u16 get_u16(const u8* p) { return (u16)(p[0] | (p[1] << 8)); }
static u32 get_u32(const u8* p) {
    return (u32)p[0] | ((u32)p[1] << 8) | ((u32)p[2] << 16) | ((u32)p[3] << 24);
}

u32 apu_snapshot_save(u8* dst) {
    u8* p = dst;
#define PUT(f) put_u32(p, s->f); p += 4;
    for (int c = 0; c < 2; c++) {
        const Fifo* s = c ? &apu.fb : &apu.fa;
        for (int i = 0; i < FIFO_ENTRIES; i++) { put_u32(p, s->data[i]); p += 4; }
        FIFO_FIELDS(PUT)
    }
    for (int i = 0; i < 4; i++) {
        const PsgCh* s = &apu.ch[i];
        PSG_FIELDS(PUT)
    }
#undef PUT
    for (int b = 0; b < 2; b++)
        for (int i = 0; i < WAVE_BANK_BYTES; i++) *p++ = apu.wave[b][i];
    for (int i = 0; i < 0x50 / 2; i++) { put_u16(p, apu.regs[i]); p += 2; }
    put_u32(p, apu.sample_acc); p += 4;
    put_u32(p, apu.seq_acc);    p += 4;
    put_u32(p, apu.seq_step);   p += 4;
    return (u32)(p - dst);
}

u32 apu_snapshot_load(const u8* src) {
    const u8* p = src;
#define GET(f) s->f = get_u32(p); p += 4;
    for (int c = 0; c < 2; c++) {
        Fifo* s = c ? &apu.fb : &apu.fa;
        for (int i = 0; i < FIFO_ENTRIES; i++) { s->data[i] = get_u32(p); p += 4; }
        FIFO_FIELDS(GET)
        s->pending_lo = 0;
    }
    for (int i = 0; i < 4; i++) {
        PsgCh* s = &apu.ch[i];
        PSG_FIELDS(GET)
    }
#undef GET
    for (int b = 0; b < 2; b++)
        for (int i = 0; i < WAVE_BANK_BYTES; i++) apu.wave[b][i] = *p++;
    for (int i = 0; i < 0x50 / 2; i++) { apu.regs[i] = get_u16(p); p += 2; }
    apu.sample_acc = get_u32(p); p += 4;
    apu.seq_acc    = get_u32(p); p += 4;
    apu.seq_step   = get_u32(p); p += 4;
    return (u32)(p - src);
}

_Static_assert(APU_SNAP_CALC == APU_SNAPSHOT_BYTES,
               "apu.h APU_SNAPSHOT_BYTES != serialized size; update both");
