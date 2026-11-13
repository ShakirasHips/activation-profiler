//! The site's duck, in the terminal: the heading duck with its moods (`front-end/guesser/head-duck.js`) and the
//! pond scenes shown while a reply is written (`front-end/chat/duck.js`). ASCII only, so every row lines up.

/// The heading duck. Only single characters change, so it keeps its shape.
const HEAD: [&str; 4] = ["  __", "<(o )___", " ( ._> /", "  `---'"];
pub const HEAD_WIDTH: usize = 9;

/// The heading duck with this eye, and `over` (a z, a note) in the row above its head from column 5.
pub fn head(eye: char, over: &str) -> Vec<String> {
    let mut lines: Vec<String> = HEAD.iter().map(|l| l.to_string()).collect();
    lines[1] = HEAD[1].replacen('o', &eye.to_string(), 1);
    lines[0] = format!("{:<5}{over}", HEAD[0]);
    lines.iter().map(|l| format!("{l:<HEAD_WIDTH$}")).collect()
}

pub const POND: usize = 24;
const ROWS: usize = 4;
const RIGHT: [&str; 4] = ["     __  ", " ___( o)>", " \\ <_. ) ", "  `---'  "];
const LEFT: [&str; 4] = ["   __    ", " <(o )___", "  ( ._> /", "   `---' "];
const CHICK_LEFT: &str = "<(')";
const W: i32 = 9;

type Rows = Vec<Vec<char>>;

fn pond() -> Rows {
    vec![vec![' '; POND]; ROWS]
}

/// A sprite drawn in at (x, y): anything off the pond is clipped, and its spaces are see-through.
fn draw(rows: &mut Rows, sprite: &[String], x: i32, y: i32) {
    for (dy, line) in sprite.iter().enumerate() {
        let r = y + dy as i32;
        if r < 0 || r as usize >= ROWS {
            continue;
        }
        for (k, ch) in line.chars().enumerate() {
            let c = x + k as i32;
            if ch != ' ' && c >= 0 && (c as usize) < POND {
                rows[r as usize][c as usize] = ch;
            }
        }
    }
}

fn sprite(lines: &[&str]) -> Vec<String> {
    lines.iter().map(|l| l.to_string()).collect()
}

fn blinking(lines: &[&str], i: usize) -> Vec<String> {
    lines.iter().map(|l| if i % 23 == 0 { l.replace('o', "-") } else { l.to_string() }).collect()
}

fn water(i: usize) -> String {
    (0..POND).map(|k| [' ', '~', ' ', '-'][(k + i) % 4]).collect()
}

fn picture(rows: Rows, sea: String) -> Vec<String> {
    rows.into_iter().map(|r| r.into_iter().collect()).chain([sea]).collect()
}

/// Back and forth across the pond, turning at each end.
fn swim(i: usize) -> Vec<String> {
    let span = POND - W as usize;
    let step = i % (2 * span);
    let right = step < span;
    let mut rows = pond();
    draw(&mut rows, &blinking(if right { &RIGHT } else { &LEFT }, i), if right { step } else { 2 * span - step } as i32, 0);
    picture(rows, water(i))
}

/// A duck and two ducklings cross from right to left, then come round again.
fn ducklings(i: usize) -> Vec<String> {
    let track = POND as i32 + W + 12;
    let x = POND as i32 - (i as i32 % track);
    let mut rows = pond();
    draw(&mut rows, &blinking(&LEFT, i), x, 0);
    draw(&mut rows, &sprite(&[CHICK_LEFT]), x + W + 1 + ((i >> 1) % 2) as i32, 3);
    draw(&mut rows, &sprite(&[CHICK_LEFT]), x + W + 6, 3);
    picture(rows, water(i))
}

/// Sits, ducks under (bubbles come up), and pops back up with a splash.
fn dive(i: usize) -> Vec<String> {
    let (t, x) = (i % 30, 7);
    let mut rows = pond();
    let depth = match t {
        0..8 => 0,
        8..10 => 1,
        10..12 => 2,
        12..20 => 4,
        20 => 2,
        21 => 1,
        _ => 0,
    };
    draw(&mut rows, &blinking(&RIGHT, i), x, depth);
    if (12..20).contains(&t) {
        let b = t - 12;
        draw(&mut rows, &sprite(&["o"]), x + 4 + (b % 2) as i32, 3 - (b % 4) as i32);
        if b > 1 {
            draw(&mut rows, &sprite(&["."]), x + 6, 3 - ((b + 2) % 4) as i32);
        }
    }
    if (20..23).contains(&t) {
        draw(&mut rows, &sprite(&["\\ ' /"]), x + 2, 0);
    }
    picture(rows, water(i))
}

/// Asleep, with z's drifting up from its head.
fn sleep(i: usize) -> Vec<String> {
    let (mut rows, x) = (pond(), 6);
    draw(&mut rows, &RIGHT.iter().map(|l| l.replace('o', "-")).collect::<Vec<_>>(), x, 0);
    for k in 0..3 {
        let t = (i + 6 * k) % 18;
        if t < 12 {
            draw(&mut rows, &sprite(&[if t < 6 { "z" } else { "Z" }]), x + 10 + (t >> 2) as i32, 2 - (t >> 2) as i32);
        }
    }
    picture(rows, water(i >> 1))
}

/// Paddles in place and quacks now and then.
fn quack(i: usize) -> Vec<String> {
    let (t, mut rows, x) = (i % 16, pond(), 11);
    draw(&mut rows, &blinking(&LEFT, i), x + ((i >> 2) % 2) as i32, 0);
    if (6..12).contains(&t) {
        draw(&mut rows, &sprite(&[if t < 9 { "quack!" } else { "quack" }]), x - 6, 1);
    }
    picture(rows, water(i))
}

pub const SCENES: [fn(usize) -> Vec<String>; 5] = [swim, ducklings, dive, sleep, quack];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pond_never_changes_size() {
        for scene in SCENES {
            for i in 0..200 {
                let rows = scene(i);
                assert_eq!(rows.len(), ROWS + 1);
                assert!(rows.iter().all(|r| r.chars().count() == POND && r.is_ascii()), "{rows:?}");
            }
        }
        assert!(head('o', "").iter().all(|l| l.chars().count() == HEAD_WIDTH));
        assert_eq!(head('^', "z")[0], "  __ z   ");
    }
}
