# Team and player rating methodology (V2.5.1)

Ratings are **display and context** values (Team Intelligence, Player Intelligence, squad breakdowns). The match
probabilities come from the seven-model ensemble and are not fed by these ratings, because squad ratings cannot be
validated on past matches (no historical squad data of this kind exists in the free sources).

## What is measured from data, and what is judgement

| Quantity | Source | Status |
|---|---|---|
| Matches needed to trust a rate, `k` (attack 8.5, defence 16.8, goal difference 6.9, points 8.6) | variance components over 220 team-seasons (11 seasons) | **measured** |
| Season-to-season persistence `rho` (attack 0.72, defence 0.55) | same | **measured** |
| Promoted-club starting level (attack -0.92 SD, defence +0.98 SD goals against) | same (30 promoted team-seasons) | **measured** |
| Price-to-performance slope per position and skill group | regression on players with prior-season minutes | **measured** |
| Performance / squad split 65 / 35, unit weights (attack .25, midfield .20, defence .25, goalkeeper .15, depth .15), role weights, pseudo-sample sizes `k_g`, prior-evidence discount 0.6 | original methodology / expert judgement | **judgement, not fitted** |

## Player ratings (`src/ratings/players.py`)
1. **Per-90 metrics per position.** Current season (FPL bootstrap): xG, goals, threat; xA, assists, creativity; defensive contributions,
   clean sheets, xGC; goalkeepers on goals prevented (xGC minus goals conceded), clean sheets, penalty saves. Prior season (2025/26 through GW35,
   526 players): xG, goals, shots on target, shots; xA, assists, key passes, big chances created, final-third passes; tackles, interceptions, clearances,
   recoveries, aerial duels; goalkeepers on save %, goals prevented, clean sheets, errors. Each metric is z-scored within position among players with enough minutes.
2. **Evidence-weighted combination** per skill group `g`:
   `z_g = (n_cur*cur_g + 0.6*n_prior*prior_g + k_g*beta_g*z_price) / (n_cur + 0.6*n_prior + k_g)` with `n` in 90-minute units.
   A player with no minutes is rated by price alone.
3. **Role score**: forwards 55/35/10, midfielders 25/50/25, defenders 10/20/70 (attack / creativity / defending); goalkeepers on goalkeeping only.
4. **Rating** = 100 x normal CDF of the role z-score. **Confidence** = `n_eff / (n_eff + k)`; labels Very low (<0.30), Low, Medium, High (>=0.75).
5. **Basis** is shown for every player: Current season + 2025/26, Current season, 2025/26 season, Limited evidence, or Price-implied.
   In the shipped data 273 players are rated from 2025/26 evidence, 62 on limited evidence and 335 are price-implied (new signings and
   promoted-club players). The live FPL feed adds current-season minutes and per-90 data on the next refresh.
6. **Consistency** is represented by `Availability_Share` (minutes relative to the minutes available). Per-match variance is not in the free
   feeds, so a true variance-based consistency score is not claimed.
7. **Transfers / squad membership** come from the live FPL club field; the mapping file only supplies the prior-season link.
   Players whose 2025/26 record could not be matched are labelled as such.

## Team ratings (`src/ratings/teams.py`)
- **Performance (65%)**, on a fixed historical scale: goals for (attack), goals against (defence), goal difference (midfield "control" proxy,
  because no free source offers possession), and goalkeeper performance from the FBref snapshot (static; flagged). Each rate is shrunk toward last
  season's level by the measured weight `n / (n + k)` (about 46-54% on 10 matches). Promoted clubs use the measured promoted level.
- **Squad quality (35%)**: role-weighted XI (1 GK, 4 DEF, 3 MID, 3 attackers) and a balanced seven-player bench from the player ratings, standardised
  across the 20 clubs and winsorised at +/-2 SD so one outlier cannot dominate.
- **Score** = 100 x normal CDF of the blended z. Nothing is rescaled to force a maximum: the top team (Manchester City) comes out at **90.4**
  (92.6 before the winsorisation was added), against a 91-92 target. A component can be `n/a` when no performance evidence exists; it is then squad-only.
- Exposed per team: overall, five components, performance vs squad split, `Rating_Confidence`, `Squad_Evidence_Share`, prior-season weight.

## Known limitations
- Squad quality cannot be backtested, so the 35% weight is unvalidated.
- With the shipped offline snapshot, many club XIs include price-implied players (e.g. promoted clubs have a squad evidence share near zero); their ratings are
  deliberately low-confidence and the UI says so.
- Goalkeeper performance uses a static FBref snapshot until the live FPL goalkeeper xGC feed arrives.
