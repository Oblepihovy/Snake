# Battlesnake: simultaneous-move minimax (iterative deepening, alpha-beta)
# with a Voronoi-territory evaluation.
#
# Supports: standard, royale (hazards), wrapped, constrictor, solo, 1v1 and
# multi-snake games. Drop-in replacement for the starter main.py
# (exposes info / start / end / move).
#
# How it works
#   1. Exact forward simulation of the official rules (move, starvation,
#      food, hazards, body / head-to-head collisions).
#   2. Search: I pick a move, the nearest opponents (up to MAX_ADVERSARIES)
#      pick the reply that is worst for me (they are assumed to know my move,
#      which makes the snake careful). Far-away opponents follow a cheap
#      heuristic. Iterative deepening until the time budget is used.
#   3. Leaf evaluation: Voronoi territory (cells I reach before anyone else,
#      with tails vacating over time), length advantage, hunger/food distance,
#      trapped-opponent bonus, hazard penalty.
#   4. Fallback when the search sees a forced loss: pick the move with the
#      best heuristic outcome instead of an arbitrary one.

import itertools
import time
import typing

MOVES = ["up", "down", "left", "right"]

# ---------------------------------------------------------------- tunables
TIME_FRACTION = 0.40      # max share of the game's timeout we allow ourselves
SAFETY_MS = 80            # always keep this much slack for the network/server
MIN_BUDGET_MS = 25        # never think less than this
DEBUG = False             # per-move print (stdout I/O can be slow on some hosts)
MAX_DEPTH = 40            # iterative-deepening cap (time is the real limit)
MAX_ADVERSARIES = 2       # opponents searched adversarially (others heuristic)

W_TERRITORY = 1.0         # my cells - mean opponent cells
W_LENGTH_DIFF = 3.0       # (my length - longest opponent), clamped to +-8
W_LENGTH = 1.5            # raw own length (encourages eating)
W_TRAPPED = 1.5           # bonus per cell an opponent is short of its length
W_SELF_TRAPPED = 4.0      # penalty per cell I am short of my length
HAZARD_PENALTY = 6.0

LOSS = -100000
WIN = 100000
DRAW = -30000
INF = 10 ** 9


_last_compute_ms = [0.0]
_net_overhead_ms = 0.0   # estimated round-trip overhead outside our own compute


class _Timeout(Exception):
    pass


# ---------------------------------------------------------------- geometry
_GEO_CACHE: typing.Dict[tuple, tuple] = {}


def _build_neighbors(w: int, h: int, wrapped: bool):
    key = (w, h, wrapped)
    if key in _GEO_CACHE:
        return _GEO_CACHE[key]
    neigh = []
    for y in range(h):
        for x in range(w):
            row = []
            # order matches MOVES: up, down, left, right
            for dx, dy in ((0, 1), (0, -1), (-1, 0), (1, 0)):
                nx, ny = x + dx, y + dy
                if wrapped:
                    nx %= w
                    ny %= h
                if 0 <= nx < w and 0 <= ny < h:
                    row.append(ny * w + nx)
                else:
                    row.append(-1)
            neigh.append(row)
    nlist = [[c for c in row if c >= 0] for row in neigh]
    _GEO_CACHE[key] = (neigh, nlist)
    return neigh, nlist


class _Geo:
    pass


def _make_geo(gs: typing.Dict) -> _Geo:
    board = gs["board"]
    w, h = board["width"], board["height"]
    rs = gs["game"].get("ruleset", {}) or {}
    name = rs.get("name", "standard")
    settings = rs.get("settings", {}) or {}

    G = _Geo()
    G.w, G.h, G.n_cells = w, h, w * h
    G.wrapped = name == "wrapped"
    G.constrictor = name == "constrictor"
    G.neigh, G.nlist = _build_neighbors(w, h, G.wrapped)
    G.hazard = set(p["y"] * w + p["x"] for p in board.get("hazards", []) or [])
    G.hazard_damage = settings.get("hazardDamagePerTurn", 14) or 0
    G.timeout = gs["game"].get("timeout", 500) or 500
    G.cx, G.cy = (w - 1) / 2.0, (h - 1) / 2.0
    return G


def _parse(gs: typing.Dict, G: _Geo):
    board = gs["board"]
    w = G.w
    you = gs["you"]

    def cell(p):
        return p["y"] * w + p["x"]

    bodies = [[cell(p) for p in you["body"]]]
    healths = [you["health"]]
    for s in board["snakes"]:
        if s["id"] == you["id"]:
            continue
        bodies.append([cell(p) for p in s["body"]])
        healths.append(s["health"])
    food = frozenset(cell(p) for p in board["food"])
    return bodies, healths, food


# ---------------------------------------------------------------- rules sim
def _step(bodies, healths, food, moves, G):
    """Advance one turn. Returns (bodies, healths, food); dead snakes -> None."""
    n = len(bodies)
    nbodies = [None] * n
    nhealth = [0] * n
    eaten = []
    neigh = G.neigh

    for i in range(n):
        b = bodies[i]
        if b is None:
            continue
        head = neigh[b[0]][moves[i]]
        if head < 0:
            continue  # out of bounds
        if G.constrictor:
            nb = [head] + b
            h = 100
        else:
            h = healths[i] - 1
            if head in food:
                h = 100
                eaten.append(head)
                nb = [head] + b            # grow: tail stays
            else:
                if head in G.hazard:
                    h -= G.hazard_damage
                nb = [head] + b[:-1]
        if h <= 0:
            continue
        nbodies[i] = nb
        nhealth[i] = h

    # collisions (simultaneous)
    occupied = set()
    heads = {}
    for i in range(n):
        nb = nbodies[i]
        if nb is None:
            continue
        occupied.update(nb[1:])
        heads.setdefault(nb[0], []).append(i)

    dead = []
    for i in range(n):
        nb = nbodies[i]
        if nb is not None and nb[0] in occupied:
            dead.append(i)
    for idxs in heads.values():
        if len(idxs) > 1:
            longest = max(len(nbodies[i]) for i in idxs)
            winners = [i for i in idxs if len(nbodies[i]) == longest]
            for i in idxs:
                if len(winners) > 1 or i != winners[0]:
                    dead.append(i)
    for i in dead:
        nbodies[i] = None

    nfood = food.difference(eaten) if eaten else food
    return nbodies, nhealth, nfood


def _blocked(bodies, G):
    s = set()
    for b in bodies:
        if b is not None:
            s.update(b if G.constrictor else b[:-1])
    return s


def _safe_moves(body, blocked, G):
    row = G.neigh[body[0]]
    return [d for d in range(4) if row[d] >= 0 and row[d] not in blocked]


def _heur_move(body, health, blocked, food, G):
    """Cheap policy for far-away opponents: stay open, drift to food if hungry."""
    head = body[0]
    w = G.w
    best, best_s = 0, -1e18
    fcoords = None
    if food and health < 60:
        fcoords = [divmod(f, w) for f in food]
    for d in range(4):
        c = G.neigh[head][d]
        if c < 0 or c in blocked:
            continue
        s = 3.0 * sum(1 for nb in G.nlist[c] if nb not in blocked)
        if fcoords:
            cy, cx = divmod(c, w)
            s -= 0.5 * min(abs(cx - fx) + abs(cy - fy) for fy, fx in fcoords)
        if s > best_s:
            best_s, best = s, d
    return best


# ---------------------------------------------------------------- evaluation
def _voronoi(bodies, food, G):
    """Multi-source BFS. Returns (cells owned per snake, my distance to food).

    `lock[c]` is the turn from which cell c is enterable; claimed cells get a
    huge value so one comparison covers both "occupied" and "already visited".
    """
    N = G.n_cells
    n = len(bodies)
    big = 10 ** 6
    lock = [0] * N
    lens = [0] * n
    counts = [0] * n
    frontiers = [None] * n
    for i, b in enumerate(bodies):
        if b is None:
            frontiers[i] = ()
            continue
        L = len(b)
        lens[i] = L
        if G.constrictor:
            for c in b:
                lock[c] = big
        else:
            for k, c in enumerate(b):
                fa = L - k
                if fa > lock[c]:
                    lock[c] = fa
    for i, b in enumerate(bodies):
        if b is not None:
            lock[b[0]] = big
            counts[i] = 1
            frontiers[i] = (b[0],)

    nlist = G.nlist
    claim = [-2] * N
    bl = [0] * N
    my_food_d = None
    d = 0
    while True:
        d += 1
        touched = []
        for i in range(n):
            li = lens[i]
            for c in frontiers[i]:
                for nb in nlist[c]:
                    if lock[nb] > d:
                        continue
                    cl = claim[nb]
                    if cl == -2:
                        claim[nb] = i
                        bl[nb] = li
                        touched.append(nb)
                    elif cl != i:
                        if li > bl[nb]:
                            claim[nb] = i
                            bl[nb] = li
                        elif li == bl[nb]:
                            claim[nb] = -1
        if not touched:
            break
        nf = [[] for _ in range(n)]
        for cell in touched:
            lock[cell] = big
            w_ = claim[cell]
            claim[cell] = -2
            if w_ >= 0:
                counts[w_] += 1
                nf[w_].append(cell)
                if w_ == 0 and my_food_d is None and cell in food:
                    my_food_d = d
        frontiers = nf
    return counts, my_food_d


def _evaluate(bodies, healths, food, G):
    counts, fd = _voronoi(bodies, food, G)
    me = bodies[0]
    my_len = len(me)
    hp = healths[0]
    my_t = counts[0]
    n = len(bodies)
    opp = [i for i in range(1, n) if bodies[i] is not None]

    score = 0.0
    diff = 0
    if opp:
        mean_opp = sum(counts[i] for i in opp) / len(opp)
        score += W_TERRITORY * (my_t - mean_opp)
        diff = my_len - max(len(bodies[i]) for i in opp)
        score += W_LENGTH_DIFF * max(-8, min(8, diff))
        for i in opp:
            L = len(bodies[i])
            if counts[i] < L:
                score += W_TRAPPED * (L - counts[i])
    else:
        score += my_t

    score += W_LENGTH * my_len
    if my_t < my_len:
        score -= W_SELF_TRAPPED * (my_len - my_t)

    # hunger / food
    if food and not G.constrictor:
        if fd is None:
            fd_eff = 25
            if hp < 40:
                score -= (40 - hp) * 3
        else:
            if fd > hp:
                score -= 300
            fd_eff = min(fd, 25)
        wf = 0.4 + 2.5 * max(0, 60 - hp) / 60.0
        if hp > 50 and diff >= 3:
            wf *= 0.3
        score -= wf * fd_eff

    head = me[0]
    if head in G.hazard:
        score -= HAZARD_PENALTY
    hy, hx = divmod(head, G.w)
    score -= 0.05 * (abs(hx - G.cx) + abs(hy - G.cy))
    return score


# ---------------------------------------------------------------- search
class _Ctx:
    pass


def _node(bodies, healths, food, depth, ply, alpha, beta, ctx):
    ctx.nodes += 1
    if time.perf_counter() > ctx.deadline:
        raise _Timeout()
    G = ctx.G
    if depth == 0:
        return _evaluate(bodies, healths, food, G)

    n = len(bodies)
    blocked = _blocked(bodies, G)
    my_moves = _safe_moves(bodies[0], blocked, G)
    if not my_moves:
        return LOSS + ply
    if ply == 0 and ctx.best_move_prev is not None:
        pm = ctx.best_move_prev
        my_moves.sort(key=lambda m: 0 if m == pm else 1)

    alive_adv = [i for i in ctx.adv if bodies[i] is not None]
    lists = [(_safe_moves(bodies[i], blocked, G) or [0]) for i in alive_adv]
    if alive_adv:
        w = G.w
        my_y, my_x = divmod(bodies[0][0], w)
        for k, i in enumerate(alive_adv):
            if len(lists[k]) > 1:
                row = G.neigh[bodies[i][0]]
                lists[k].sort(key=lambda d: abs(row[d] % w - my_x) + abs(row[d] // w - my_y))
    base = [0] * n
    for i in range(1, n):
        if bodies[i] is not None and i not in ctx.adv_set:
            base[i] = _heur_move(bodies[i], healths[i], blocked, food, G)

    best = -INF
    for m in my_moves:
        worst = INF
        for combo in itertools.product(*lists):
            mv = base[:]
            mv[0] = m
            for k, i in enumerate(alive_adv):
                mv[i] = combo[k]
            nb, nh, nf = _step(bodies, healths, food, mv, G)
            opp_alive = any(nb[i] is not None for i in range(1, n))
            if nb[0] is None:
                v = LOSS + ply + 1 if (n == 1 or opp_alive) else DRAW
            elif n > 1 and not opp_alive:
                v = WIN - ply - 1
            else:
                v = _node(nb, nh, nf, depth - 1, ply + 1, alpha,
                          min(beta, worst), ctx)
            if v < worst:
                worst = v
            if worst <= alpha:
                break
        if worst > best:
            best = worst
            if ply == 0:
                ctx.best_move = m
        if best > alpha:
            alpha = best
        if alpha >= beta:
            break
    return best


def _fallback(bodies, healths, food, G):
    """1-ply lookahead against heuristic opponents; used when search sees a loss."""
    n = len(bodies)
    blocked = _blocked(bodies, G)
    cands = _safe_moves(bodies[0], blocked, G)
    if not cands:
        cands = [d for d in range(4) if G.neigh[bodies[0][0]][d] >= 0]
    if not cands:
        return 0
    base = [0] * n
    for i in range(1, n):
        if bodies[i] is not None:
            base[i] = _heur_move(bodies[i], healths[i], blocked, food, G)
    best_m, best_v = cands[0], -INF
    for m in cands:
        mv = base[:]
        mv[0] = m
        nb, nh, nf = _step(bodies, healths, food, mv, G)
        v = LOSS if nb[0] is None else _evaluate(nb, nh, nf, G)
        if v > best_v:
            best_v, best_m = v, m
    return best_m


def _choose(bodies, healths, food, G, deadline):
    n = len(bodies)
    w = G.w
    hy, hx = divmod(bodies[0][0], w)

    def dist(i):
        y, x = divmod(bodies[i][0], w)
        dx, dy = abs(x - hx), abs(y - hy)
        if G.wrapped:
            dx, dy = min(dx, w - dx), min(dy, G.h - dy)
        return dx + dy

    opps = sorted(range(1, n), key=lambda i: (dist(i), -len(bodies[i])))
    ctx = _Ctx()
    ctx.G = G
    ctx.deadline = deadline
    ctx.adv = opps[:MAX_ADVERSARIES]
    ctx.adv_set = set(ctx.adv)
    ctx.nodes = 0
    ctx.best_move = None
    ctx.best_move_prev = None

    best_move, best_val, reached = None, None, 0
    last_dur = 0.0
    for depth in range(1, MAX_DEPTH + 1):
        t_start = time.perf_counter()
        # a deeper pass costs several times the previous one; don't start it
        # if it can't plausibly finish (saves time instead of wasting it)
        if depth > 2 and (deadline - t_start) < last_dur * 3.0:
            break
        ctx.best_move = None
        try:
            val = _node(bodies, healths, food, depth, 0, -INF, INF, ctx)
        except _Timeout:
            break
        if ctx.best_move is None:
            break
        last_dur = time.perf_counter() - t_start
        best_move, best_val, reached = ctx.best_move, val, depth
        ctx.best_move_prev = best_move
        if val >= WIN - 1000 or val <= LOSS + 1000:
            break  # forced result found; deeper search won't change it
    return best_move, best_val, reached, ctx.nodes


# ---------------------------------------------------------------- API
def info() -> typing.Dict:
    print("INFO")
    return {
        "apiversion": "1",
        "author": "",          # TODO: your Battlesnake username
        "color": "#e8590c",
        "head": "default",
        "tail": "default",
    }


def start(game_state: typing.Dict):
    global _net_overhead_ms
    _net_overhead_ms = 0.0
    _last_compute_ms[0] = 0.0
    print("GAME START")


def end(game_state: typing.Dict):
    print("GAME OVER\n")


def move(game_state: typing.Dict) -> typing.Dict:
    global _net_overhead_ms
    t0 = time.perf_counter()
    G = _make_geo(game_state)
    bodies, healths, food = _parse(game_state, G)

    # Latency compensation: `you.latency` is what the engine measured for our
    # previous move (compute + network). Subtract our own compute to estimate
    # the overhead and shrink the budget accordingly.
    try:
        last_lat = float(game_state["you"].get("latency", 0) or 0)
    except (TypeError, ValueError):
        last_lat = 0.0
    if last_lat > 0:
        over = max(0.0, last_lat - _last_compute_ms[0])
        _net_overhead_ms = max(over, _net_overhead_ms * 0.8)
    frac = TIME_FRACTION if last_lat > 0 else TIME_FRACTION * 0.6  # 1st move: overhead unknown
    budget_ms = min(G.timeout * frac,
                    G.timeout - _net_overhead_ms - SAFETY_MS)
    budget_ms = max(MIN_BUDGET_MS, budget_ms)
    deadline = t0 + budget_ms / 1000.0

    blocked = _blocked(bodies, G)
    safe = _safe_moves(bodies[0], blocked, G)

    if len(safe) == 1:
        m = safe[0]
        info_s = "only move"
    else:
        m, val, depth, nodes = _choose(bodies, healths, food, G, deadline)
        info_s = f"depth={depth} val={val} nodes={nodes}"
        if m is None or val is None or val <= LOSS + 1000:
            m = _fallback(bodies, healths, food, G)
            info_s += " (fallback)"

    spent = (time.perf_counter() - t0) * 1000
    _last_compute_ms[0] = spent
    if DEBUG:
        print(f"MOVE {game_state['turn']}: {MOVES[m]} [{info_s}] "
              f"{spent:.0f}ms budget={budget_ms:.0f}ms net~{_net_overhead_ms:.0f}ms")
    return {"move": MOVES[m]}


# Start server when `python main.py` is run
if __name__ == "__main__":
    from server import run_server

    run_server({"info": info, "start": start, "move": move, "end": end})