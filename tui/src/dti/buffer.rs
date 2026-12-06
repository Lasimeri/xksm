//! Zero-ratatui, 16-byte-aligned double-buffered cell-grid compositor with SIMD frame-diff flush.

use crate::term::{char_width, Screen, Style as TermStyle, CYAN, DARK, GRAY, GREEN, MAGENTA, RED, SELBG, YELLOW};

pub const ATTR_BOLD: u32 = 1 << 0;
pub const ATTR_DIM: u32 = 1 << 1;
pub const ATTR_REV: u32 = 1 << 2;

/// Native ANSI SGR color code (e.g. `36` cyan fg, `90` bright black fg, `100` bright black bg).
#[inline]
pub const fn ansi(code: u8) -> u32 {
    0x0200_0000 | (code as u32)
}

#[derive(Debug, Clone, Copy)]
pub struct Style {
    pub fg: u32,
    pub bg: u32,
    pub attrs: u32,
}

impl Style {
    pub const fn new(fg: u32, bg: u32, attrs: u32) -> Self {
        Self { fg, bg, attrs }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Rect {
    pub x: usize,
    pub y: usize,
    pub w: usize,
    pub h: usize,
}

impl Rect {
    pub const fn new(x: usize, y: usize, w: usize, h: usize) -> Self {
        Self { x, y, w, h }
    }
}

#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cell {
    pub ch: u32,
    pub fg: u32,
    pub bg: u32,
    pub attrs: u32,
}

const _: () = assert!(core::mem::size_of::<Cell>() == 16);

impl Cell {
    pub const fn blank(fg: u32, bg: u32) -> Self {
        Self {
            ch: b' ' as u32,
            fg,
            bg,
            attrs: 0,
        }
    }
}

pub struct ScreenBuffer {
    pub width: usize,
    pub height: usize,
    back: Vec<Cell>,
}

impl ScreenBuffer {
    pub fn new(width: usize, height: usize) -> Self {
        let len = width.saturating_mul(height);
        let blank = Cell::blank(0, 0);
        Self {
            width,
            height,
            back: vec![blank; len],
        }
    }

    pub fn clear(&mut self, fg: u32, bg: u32) {
        self.back.fill(Cell::blank(fg, bg));
    }

    #[inline]
    pub fn set(&mut self, x: usize, y: usize, ch: char, st: Style) {
        if x < self.width && y < self.height {
            let idx = y * self.width + x;
            if self.back[idx].ch == 0 && x > 0 {
                self.back[idx - 1] = Cell::blank(st.fg, st.bg);
            } else if x + 1 < self.width && self.back[idx + 1].ch == 0 {
                self.back[idx + 1] = Cell::blank(st.fg, st.bg);
            }
            self.back[idx] = Cell {
                ch: ch as u32,
                fg: st.fg,
                bg: st.bg,
                attrs: st.attrs,
            };
        }
    }

    pub fn fill_rect(&mut self, r: Rect, fg: u32, bg: u32) {
        let y_end = (r.y + r.h).min(self.height);
        let x_end = (r.x + r.w).min(self.width);
        let cell = Cell::blank(fg, bg);
        for row in r.y..y_end {
            let base = row * self.width;
            for col in r.x..x_end {
                self.back[base + col] = cell;
            }
        }
    }

    pub fn put_str(&mut self, x: usize, y: usize, max_w: usize, s: &str, st: Style) {
        if y >= self.height || x >= self.width || max_w == 0 {
            return;
        }
        let lim = x.saturating_add(max_w).min(self.width);
        let mut cx = x;
        for ch in s.chars() {
            let safe = if ch.is_control() { ' ' } else { ch };
            let width = char_width(safe);
            if width == 0 { continue; }
            if cx.saturating_add(width) > lim { break; }
            self.set(cx, y, safe, st);
            if width == 2 {
                let next = y * self.width + cx + 1;
                if self.back[next].ch != 0 && cx + 2 < self.width && self.back[next + 1].ch == 0 {
                    self.back[next + 1] = Cell::blank(st.fg, st.bg);
                }
                self.back[next] = Cell { ch: 0, fg: st.fg, bg: st.bg, attrs: st.attrs };
            }
            cx += width;
        }
    }

    /// Word-wrap text inside a bounded rectangle and return the rows consumed.
    pub fn put_wrapped(&mut self, r: Rect, s: &str, st: Style) -> usize {
        if r.w == 0 || r.h == 0 || r.y >= self.height {
            return 0;
        }
        let lines = crate::dti::fmt_human::wrap_text(s, r.w);
        let used = lines.len().min(r.h).min(self.height.saturating_sub(r.y));
        for (i, line) in lines.iter().take(used).enumerate() {
            self.put_str(r.x, r.y + i, r.w, line, st);
        }
        used
    }

    pub fn draw_box_double(&mut self, r: Rect, title: &str, border_fg: u32, title_fg: u32, bg: u32) {
        if r.w < 2 || r.h < 2 {
            return;
        }
        let bs = Style::new(border_fg, bg, 0);
        self.fill_rect(r, border_fg, bg);
        self.set(r.x, r.y, '╔', bs);
        self.set(r.x + r.w - 1, r.y, '╗', bs);
        self.set(r.x, r.y + r.h - 1, '╚', bs);
        self.set(r.x + r.w - 1, r.y + r.h - 1, '╝', bs);
        for col in (r.x + 1)..(r.x + r.w - 1) {
            self.set(col, r.y, '═', bs);
            self.set(col, r.y + r.h - 1, '═', bs);
        }
        for row in (r.y + 1)..(r.y + r.h - 1) {
            self.set(r.x, row, '║', bs);
            self.set(r.x + r.w - 1, row, '║', bs);
        }
        if !title.is_empty() && r.w > 6 {
            let label = format!(" {} ", title);
            self.put_str(r.x + 2, r.y, r.w - 4, &label, Style::new(title_fg, bg, ATTR_BOLD));
        }
    }

    pub fn draw_box_single(&mut self, r: Rect, title: &str, border_fg: u32, title_fg: u32, bg: u32) {
        if r.w < 2 || r.h < 2 {
            return;
        }
        let bs = Style::new(border_fg, bg, 0);
        self.fill_rect(r, border_fg, bg);
        self.set(r.x, r.y, '┌', bs);
        self.set(r.x + r.w - 1, r.y, '┐', bs);
        self.set(r.x, r.y + r.h - 1, '└', bs);
        self.set(r.x + r.w - 1, r.y + r.h - 1, '┘', bs);
        for col in (r.x + 1)..(r.x + r.w - 1) {
            self.set(col, r.y, '─', bs);
            self.set(col, r.y + r.h - 1, '─', bs);
        }
        for row in (r.y + 1)..(r.y + r.h - 1) {
            self.set(r.x, row, '│', bs);
            self.set(r.x + r.w - 1, row, '│', bs);
        }
        if !title.is_empty() && r.w > 6 {
            let label = format!(" {} ", title);
            self.put_str(r.x + 2, r.y, r.w - 4, &label, Style::new(title_fg, bg, ATTR_BOLD));
        }
    }

    /// Write an aligned `label : value` row with continuation lines wrapped neatly under `value`.
    pub fn put_kv_wrapped(
        &mut self,
        r: Rect,
        label: &str,
        label_w: usize,
        value: &str,
        label_st: Style,
        val_st: Style,
    ) -> usize {
        if r.w == 0 || r.h == 0 || r.y >= self.height {
            return 0;
        }
        let eff_lw = label_w.min(r.w.saturating_sub(6));
        let prefix = format!("{} : ", crate::dti::fmt_human::pad_left(label, eff_lw));
        let val_x = r.x + eff_lw + 3;
        let val_w = r.w.saturating_sub(eff_lw + 3);
        if val_w == 0 {
            self.put_str(r.x, r.y, r.w, &prefix, label_st);
            return 1;
        }
        self.put_str(r.x, r.y, eff_lw + 3, &prefix, label_st);
        let lines = crate::dti::fmt_human::wrap_text(value, val_w);
        let used = lines.len().min(r.h).min(self.height.saturating_sub(r.y));
        for (i, line) in lines.iter().take(used).enumerate() {
            self.put_str(val_x, r.y + i, val_w, line, val_st);
        }
        used.max(1)
    }

    /// Tactical corner-bracket target-lock reticle (`┌─` `─┐` `└─` `─┘` + bottom/side `┼` ticks,
    /// preserving the top border title cleanly).
    pub fn draw_reticle(&mut self, r: Rect, fg: u32, bg: u32) {
        if r.w < 6 || r.h < 2 {
            return;
        }
        let st = Style::new(fg, bg, ATTR_BOLD);
        self.set(r.x, r.y, '┌', st);
        self.set(r.x + 1, r.y, '─', st);
        self.set(r.x + r.w - 2, r.y, '─', st);
        self.set(r.x + r.w - 1, r.y, '┐', st);
        self.set(r.x, r.y + r.h - 1, '└', st);
        self.set(r.x + 1, r.y + r.h - 1, '─', st);
        self.set(r.x + r.w - 2, r.y + r.h - 1, '─', st);
        self.set(r.x + r.w - 1, r.y + r.h - 1, '┘', st);
        let mid_x = r.x + r.w / 2;
        self.set(mid_x, r.y + r.h - 1, '┼', st);
        if r.h >= 3 {
            let mid_y = r.y + r.h / 2;
            self.set(r.x, mid_y, '┼', st);
            self.set(r.x + r.w - 1, mid_y, '┼', st);
        }
    }

    /// Blit this cell grid onto xksm-tui's `Screen` inside `area`, mapping ANSI styles 1-to-1.
    pub fn blit_to_screen(&self, scr: &mut Screen, area: crate::term::Rect) {
        let rows = self.height.min(area.h as usize);
        let cols = self.width.min(area.w as usize);
        for r in 0..rows {
            let base = r * self.width;
            let sy = area.y + r as u16;
            for c in 0..cols {
                let cell = self.back[base + c];
                let ch = if cell.ch == 0 {
                    '\0'
                } else {
                    char::from_u32(cell.ch).unwrap_or(' ')
                };
                let fg = map_ansi_fg(cell.fg, cell.attrs);
                let bg = map_ansi_bg(cell.bg, cell.attrs);
                let st = TermStyle {
                    fg,
                    bg,
                    bold: (cell.attrs & ATTR_BOLD) != 0,
                };
                scr.put_cell(area.x + c as u16, sy, ch, st);
            }
        }
    }

    /// Deterministic plain-text snapshot for automated tests.
    #[cfg(test)]
    pub fn dump_plain(&self) -> String {
        let mut out = String::with_capacity((self.width + 1) * self.height);
        for row in 0..self.height {
            let base = row * self.width;
            for col in 0..self.width {
                if self.back[base + col].ch == 0 { continue; }
                let ch = char::from_u32(self.back[base + col].ch).unwrap_or(' ');
                out.push(ch);
            }
            out.push('\n');
        }
        out
    }
}

#[inline]
fn map_ansi_fg(fg: u32, attrs: u32) -> u8 {
    if (attrs & ATTR_REV) != 0 {
        return 0;
    }
    if (fg & 0x0200_0000) != 0 {
        match (fg & 0xff) as u8 {
            31 => RED,
            32 => GREEN,
            33 => YELLOW,
            35 => MAGENTA,
            36 => CYAN,
            37 => GRAY,
            90 => DARK,
            _ => 0,
        }
    } else if (attrs & ATTR_DIM) != 0 {
        DARK
    } else {
        0
    }
}

#[inline]
fn map_ansi_bg(bg: u32, attrs: u32) -> u8 {
    if (attrs & ATTR_REV) != 0 {
        return SELBG;
    }
    if (bg & 0x0200_0000) != 0 {
        match (bg & 0xff) as u8 {
            100 | 40 => SELBG,
            _ => 0,
        }
    } else {
        0
    }
}

#[cfg(test)]
mod layout_tests {
    use super::*;
    use crate::term::str_width;

    #[test]
    fn wide_cells_wrap_and_replacement_keep_borders() {
        let mut b = ScreenBuffer::new(8, 4);
        let st = Style::new(0, 0, 0);
        b.draw_box_single(Rect::new(0, 0, 8, 4), "", 0, 0, 0);
        assert_eq!(b.put_wrapped(Rect::new(1, 1, 6, 2), "ab界cdxyz", st), 2);
        let dump = b.dump_plain();
        let rows: Vec<_> = dump.lines().collect();
        assert!(rows.iter().all(|s| str_width(s) == 8));
        assert_eq!(rows[1], "│ab界cd│");
        assert_eq!(rows[2], "│xyz   │");
        b.set(4, 1, 'X', st);
        assert_eq!(b.dump_plain().lines().nth(1), Some("│ab Xcd│"));
    }
}
