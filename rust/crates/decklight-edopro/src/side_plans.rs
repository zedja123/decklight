//! Learned side decking in a room: recognise the opponent's deck, swap by its plan, choose who starts.
//!
//! The plans come from `scripts/train/side_deck.py` (`final.json`); see `docs/design/side-plans-in-rooms.md`.
//! They exist only for the decks of that training run, so anything else (our deck, or a deck we do not recognise)
//! means no swaps.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use decklight_cards::{Deck, parse_ydk};
use serde_json::{Value, json};

use crate::match_memory::{Counts, MatchMemory};

type Swap = (u32, u32); // (code in, code out)

/// Characteristic cards needed to name a deck, and their least share among the cards that say anything (a card in
/// several of the known decks does not). Drawn from 679 public and pool lists, 20 samples each: with 12 different
/// cards seen, the trained lists were recognised in 100% of samples, other lists of the same types in 58%, and 2.7%
/// of the other decks were taken for a trained one, nearly all of them variants that share its engine.
const MIN_CARDS: usize = 3;
const MIN_SHARE: f64 = 0.4;

#[derive(Clone, Debug, Default)]
pub struct SidePlans {
    decks: BTreeMap<String, Deck>,
    /// (deck, opponent, going first) -> swaps
    swaps: BTreeMap<(String, String, bool), Vec<Swap>>,
    /// (deck, opponent) that win more often going second
    second: BTreeSet<(String, String)>,
}

/// What to do before the next duel of a match.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Siding {
    pub opponent: Option<String>,
    /// The seat the swaps are for. The deck goes out before the loser chooses who starts, so the winner expects the
    /// loser's better seat.
    pub first: bool,
    pub swaps: Vec<Swap>,
    pub main: Vec<u32>,
    pub side: Vec<u32>,
}

impl Siding {
    pub fn to_json(&self) -> Value {
        json!({"opponent": self.opponent, "first": self.first, "swaps": self.swaps})
    }
}

impl SidePlans {
    /// `final.json` of a training run. The lists of its decks are read from the folder `decks` beside it, or from
    /// `pool` if there is none (an installed bot has no repository).
    pub fn load(path: &Path, pool: &Path) -> Result<SidePlans, String> {
        let read = |p: &Path| std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()));
        let beside = path.with_file_name("decks");
        let pool = if beside.is_dir() { &beside } else { pool };
        let v: Value = serde_json::from_str(&read(path)?).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::parse(&v, |name| Ok(parse_ydk(&read(&pool.join(format!("{name}.ydk")))?)))
            .map_err(|e| format!("side plans {}: {e}", path.display()))
    }

    pub fn parse(v: &Value, deck: impl Fn(&str) -> Result<Deck, String>) -> Result<SidePlans, String> {
        let text = |v: &Value| v.as_str().map(String::from).ok_or("expected a deck name".to_string());
        let code = |v: &Value| v.as_u64().and_then(|c| u32::try_from(c).ok()).ok_or("expected a card code".to_string());
        let mut out = SidePlans::default();
        for c in v["contexts"].as_array().ok_or("no contexts")? {
            let (me, opp) = (text(&c["deck"])?, text(&c["opp"])?);
            for name in [&me, &opp] {
                if !out.decks.contains_key(name) {
                    out.decks.insert(name.clone(), deck(name)?);
                }
            }
            let swaps = c["best"].as_array().ok_or("a context without a plan")?;
            let swaps = swaps.iter().map(|s| Ok((code(&s[0])?, code(&s[1])?))).collect::<Result<Vec<_>, String>>()?;
            apply(&out.decks[&me], &swaps)
                .ok_or_else(|| format!("{me} against {opp}: the plan does not fit the deck"))?;
            out.swaps.insert((me, opp, c["first"].as_bool().ok_or("a context without a seat")?), swaps);
        }
        for p in v["second"].as_array().ok_or("no seat list")? {
            out.second.insert((text(&p[0])?, text(&p[1])?));
        }
        Ok(out)
    }

    /// The training deck with exactly these cards, in any order.
    pub fn own_deck(&self, deck: &Deck) -> Option<&str> {
        let sorted = |v: &[u32]| {
            let mut v = v.to_vec();
            v.sort_unstable();
            v
        };
        let key = |d: &Deck| [sorted(&d.main), sorted(&d.extra), sorted(&d.side)];
        self.decks.iter().find(|(_, d)| key(d) == key(deck)).map(|(n, _)| n.as_str())
    }

    /// The deck these cards belong to, if they say so clearly.
    pub fn recognise(&self, seen: &Counts) -> Option<&str> {
        let mut own: BTreeMap<&str, usize> = BTreeMap::new();
        let mut telling = 0;
        for code in seen.keys() {
            let holds = |d: &Deck| [&d.main, &d.extra, &d.side].iter().any(|v| v.contains(code));
            let mut has = self.decks.iter().filter(|(_, d)| holds(d));
            match (has.next(), has.next()) {
                (Some(_), Some(_)) => {}
                (Some((name, _)), None) => {
                    telling += 1;
                    *own.entry(name).or_default() += 1;
                }
                _ => telling += 1,
            }
        }
        let (name, n) = own.into_iter().max_by_key(|&(_, n)| n)?;
        (n >= MIN_CARDS && n as f64 >= MIN_SHARE * telling as f64).then_some(name)
    }

    fn starts(&self, deck: &str, opp: &str) -> bool {
        !self.second.contains(&(deck.to_string(), opp.to_string()))
    }

    /// The deck for the next duel. `deck` is the registered one: plans never build on an earlier duel's swaps.
    pub fn side(&self, deck: &Deck, memory: &MatchMemory) -> Siding {
        let own = self.own_deck(deck);
        let opponent = own.and_then(|_| self.recognise(&memory.revealed())).map(String::from);
        let mut out = Siding { opponent, first: true, swaps: vec![], main: deck.main.clone(), side: deck.side.clone() };
        let (Some(own), Some(opp)) = (own, &out.opponent) else { return out };
        let Some(last) = memory.duels.last() else { return out };
        out.first = match last.winner {
            Some(w) if w == last.seat => !self.starts(opp, own),
            Some(w) if w == 1 - last.seat => self.starts(own, opp),
            _ => last.we_started == Some(false), // a draw: the other player probably starts, as in the training's test
        };
        let swaps = self.swaps.get(&(own.to_string(), opp.clone(), out.first)).cloned().unwrap_or_default();
        if let Some((main, side)) = apply(deck, &swaps) {
            (out.swaps, out.main, out.side) = (swaps, main, side);
        }
        out
    }

    /// We may choose who starts the next duel: the better seat against the recognised deck, else going first.
    pub fn go_first(&self, deck: &Deck, siding: &Siding) -> bool {
        match (self.own_deck(deck), &siding.opponent) {
            (Some(own), Some(opp)) => self.starts(own, opp),
            _ => true,
        }
    }
}

/// Every swap slot for slot, or `None` if a card is not there.
fn apply(deck: &Deck, swaps: &[Swap]) -> Option<(Vec<u32>, Vec<u32>)> {
    let (mut main, mut side) = (deck.main.clone(), deck.side.clone());
    for &(code_in, code_out) in swaps {
        let m = main.iter().position(|&c| c == code_out)?;
        let s = side.iter().position(|&c| c == code_in)?;
        std::mem::swap(&mut main[m], &mut side[s]);
    }
    Some((main, side))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::match_memory::DuelMemory;

    fn deck(name: &str) -> Result<Deck, String> {
        let base = if name == "a" { 100 } else { 200 };
        // 7 is in both decks; 50 and 51 are side deck cards
        let main = (base..base + 5).chain([7]).collect();
        Ok(Deck { main, extra: vec![base + 50], side: vec![50 + base * 10, 51 + base * 10] })
    }

    fn plans() -> SidePlans {
        let v = json!({"second": [["b", "a"]], "contexts": [
            {"deck": "a", "opp": "b", "first": true, "best": [[1050, 100]]},
            {"deck": "a", "opp": "b", "first": false, "best": [[1050, 101], [1051, 7]]},
            {"deck": "b", "opp": "a", "first": true, "best": []},
            {"deck": "b", "opp": "a", "first": false, "best": [[2051, 204]]}]});
        SidePlans::parse(&v, deck).unwrap()
    }

    fn memory(seat: u8, winner: Option<u8>, we_started: bool, seen: &[u32]) -> MatchMemory {
        let revealed = Some(seen.iter().map(|&c| (c, 1)).collect());
        MatchMemory {
            duels: vec![DuelMemory { seat, winner, we_started: Some(we_started), revealed, ..Default::default() }],
        }
    }

    #[test]
    fn a_deck_is_named_only_by_its_own_cards() {
        let p = plans();
        let name = |codes: &[u32]| p.recognise(&codes.iter().map(|&c| (c, 3)).collect());
        assert_eq!(name(&[200, 201, 250]), Some("b"));
        assert_eq!(name(&[200, 201, 7]), None); // 7 says nothing, copies do not count
        assert_eq!(name(&[200, 201, 202, 900, 901, 902, 903]), Some("b")); // another list of the deck
        assert_eq!(name(&[200, 201, 202, 900, 901, 902, 903, 904]), None);
        assert_eq!(name(&[]), None);
    }

    #[test]
    fn swaps_follow_the_expected_seat() {
        let (p, a, b) = (plans(), deck("a").unwrap(), deck("b").unwrap());
        let seen_b = [200, 201, 202];
        // We lost and go first against b.
        let s = p.side(&a, &memory(0, Some(1), true, &seen_b));
        assert_eq!((s.first, s.swaps.len()), (true, 1));
        assert_eq!(s.main, [1050, 101, 102, 103, 104, 7]);
        assert_eq!(s.side, [100, 1051]);
        assert!(p.go_first(&a, &s));
        // We won: b prefers to go second, so we expect to go first.
        assert!(p.side(&a, &memory(1, Some(1), true, &seen_b)).first);
        // b lost and prefers to go second.
        let s = p.side(&b, &memory(1, Some(0), true, &[100, 101, 102]));
        assert_eq!((s.first, s.swaps.clone()), (false, vec![(2051, 204)]));
        assert!(!p.go_first(&b, &s));
        // b won: a goes first.
        assert!(!p.side(&b, &memory(1, Some(1), true, &[100, 101, 102])).first);
        // A draw: the other player starts.
        assert_eq!(p.side(&a, &memory(0, Some(2), true, &seen_b)).main, [100, 1050, 102, 103, 104, 1051]);
    }

    #[test]
    fn an_unknown_deck_on_either_side_changes_nothing() {
        let (p, a) = (plans(), deck("a").unwrap());
        let s = p.side(&a, &memory(0, Some(1), true, &[900, 901, 902]));
        assert_eq!((&s.main, &s.side, s.opponent.clone()), (&a.main, &a.side, None));
        assert!(p.go_first(&a, &s));
        let mut other = a.clone();
        other.main[0] = 999;
        let s = p.side(&other, &memory(0, Some(1), true, &[200, 201, 202]));
        assert_eq!((&s.main, s.swaps.len()), (&other.main, 0));
        // The order of the list does not matter.
        let mut shuffled = a.clone();
        shuffled.main.reverse();
        assert_eq!(p.own_deck(&shuffled), Some("a"));
    }

    #[test]
    fn a_plan_that_does_not_fit_is_refused() {
        let best = [[1050, 100], [1050, 101]]; // only one copy in the side deck
        let v = json!({"second": [], "contexts": [{"deck": "a", "opp": "b", "first": true, "best": best}]});
        assert!(SidePlans::parse(&v, deck).unwrap_err().contains("does not fit"));
    }
}
