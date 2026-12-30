import os
import random
import sys
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import chess
import chess.engine
import chess.pgn
import chess.polyglot
import torch
from maia2 import model, inference

# ===== 自动定位当前项目根目录（兼容普通 Python 与 PyInstaller .exe）=====
if getattr(sys, "frozen", False):
    BASE_DIR = os.path.dirname(sys.executable)
else:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

TAGGER_DIR = os.path.join(BASE_DIR, "tagger")
STATIC_DIR = os.path.join(BASE_DIR, "static")
INDEX_HTML = os.path.join(STATIC_DIR, "index.html")
STOCKFISH_PATH = os.path.join(BASE_DIR, "stockfish", "stockfish-windows-x86-64-universal.exe")
BOOK_PATH = os.path.join(BASE_DIR, "Elo2400.bin")

# 引入官方 Lichess tagger
sys.path.insert(0, TAGGER_DIR)
from model import Puzzle
import cook

# ===== 核心配置区 =====
OPENING_PLIES = 10
MIN_CHAIN_STEPS = 2
MAX_CHAIN_STEPS = 5
MIN_SWING_CP = 150
MIN_GAP1 = 80
MIN_GAP_NEXT = 40
MIN_PROB = 0.03
MAX_MATERIAL_DIFF = 3
TOP_K = 10
COOLDOWN_PLIES = 6

MAX_BLUNDER_LOSS_CP = 120
GUARDRAIL_TOP_K = 20

PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
}

# 只有在“严格模式（禁用纯 hangingPiece）”下，以下真正 Tactical Motif 标签才能豁免
REAL_TACTICAL_MOTIFS = {
    "fork", "pin", "skewer", "discoveredAttack", "doubleCheck",
    "sacrifice", "trappedPiece", "deflection", "attraction",
    "clearance", "interference", "intermezzo", "xRayAttack",
    "zugzwang", "exposedKing", "kingsideAttack", "queensideAttack",
    "backRankMate", "smotheredMate", "arabianMate", "anastasiaMate",
    "hookMate", "bodenMate", "dovetailMate", "mate", "mateIn1",
    "mateIn2", "mateIn3", "mateIn4", "mateIn5", "promotion", "underPromotion",
}

# ===== 启动前路径自检 =====
for label, path in [
    ("tagger 目录", TAGGER_DIR),
    ("static 目录", STATIC_DIR),
    ("前端 index.html", INDEX_HTML),
    ("Stockfish 引擎", STOCKFISH_PATH),
    ("开局谱 Elo2400.bin", BOOK_PATH),
]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"未找到 {label}: {path}，请检查文件夹结构是否完整。")

# ===== 加载本地模型（自动检测 GPU / CPU）=====
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"正在加载 Maia-2 ({device.upper()})、Stockfish、Elo2400 开局谱与 Lichess Tagger...")
maia_model = model.from_pretrained(type="rapid", device=device)
prepared = inference.prepare()
engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH)
book_reader = chess.polyglot.open_reader(BOOK_PATH)

app = FastAPI()
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# ===== 全局单人对局状态（本地使用）=====
state = {
    "max_chain_steps": 5,
    "allow_hanging_piece": True,
    "board": chess.Board(),
    "player_color": chess.WHITE,
    "target_elo": 1500,
    "cooldown": 0,
    "active_chain": None,
    "chain_pv_idx": 0,
    "forced_defense_uci": None,
    "review_log": [],
    "history": [],
    "san_history": [],
}


def tag_with_lichess(board_before_ai_mistake, ai_mistake_move, pv_moves, cp=0, puzzle_id="dual_brain"):
    game = chess.pgn.Game()
    game.setup(board_before_ai_mistake)
    node = game.add_variation(ai_mistake_move)
    for mv in pv_moves:
        node = node.add_variation(mv)
    puzzle = Puzzle(id=puzzle_id, game=game, cp=cp)
    return sorted(list(cook.cook(puzzle)))


def check_dual_brain_eligible(board, base_cp):
    my_mat = sum(len(board.pieces(pt, board.turn)) * val for pt, val in PIECE_VALUES.items())
    opp_mat = sum(len(board.pieces(pt, not board.turn)) * val for pt, val in PIECE_VALUES.items())
    if abs(my_mat - opp_mat) < MAX_MATERIAL_DIFF:
        return True
    if (my_mat < opp_mat and base_cp > 0) or (opp_mat < my_mat and base_cp < 0):
        return True
    return False


def extract_dynamic_chain(board_after_mistake, base_cp, max_steps=5):
    pv_moves, pv_sans, gaps = [], [], []
    sim_board = board_after_mistake.copy()
    is_mate = False
    first_best_cp = 0
    player_steps = 0

    for step in range(max_steps):
        if sim_board.is_game_over():
            break
        info = engine.analyse(sim_board, chess.engine.Limit(depth=10), multipv=2)
        if not info or not info[0].get("pv"):
            break

        best_score = info[0]["score"].relative
        best_cp = best_score.score(mate_score=10000)
        best_move = info[0]["pv"][0]
        second_cp = (
            info[1]["score"].relative.score(mate_score=10000)
            if len(info) > 1 else best_cp - 999
        )
        gap = best_cp - second_cp

        if step == 0:
            first_best_cp = best_cp
            if best_cp + base_cp < MIN_SWING_CP or gap < MIN_GAP1:
                return False, None
        else:
            if gap < MIN_GAP_NEXT:
                break

        if best_score.is_mate():
            is_mate = True

        pv_moves.append(best_move)
        pv_sans.append(sim_board.san(best_move))
        gaps.append(gap)
        sim_board.push(best_move)
        player_steps += 1

        if sim_board.is_game_over():
            break

        def_info = engine.analyse(sim_board, chess.engine.Limit(depth=10))
        if not def_info.get("pv"):
            break
        def_move = def_info["pv"][0]
        pv_moves.append(def_move)
        pv_sans.append(sim_board.san(def_move))
        sim_board.push(def_move)

    if player_steps < MIN_CHAIN_STEPS and not is_mate:
        return False, None

    return True, {
        "steps": player_steps,
        "pv_moves": pv_moves,
        "pv_sans": pv_sans,
        "gaps": gaps,
        "is_mate": is_mate,
        "best_cp": 10000 if is_mate else first_best_cp,
        "swing_cp": first_best_cp + base_cp,
    }


def pick_safe_maia_move(board, move_probs, base_cp):
    candidates = sorted(move_probs.items(), key=lambda x: x[1], reverse=True)[:GUARDRAIL_TOP_K]
    safe_moves, safe_weights = [], []
    best_fallback, min_loss = None, float("inf")

    for move_uci, prob in candidates:
        move = chess.Move.from_uci(move_uci)
        board.push(move)
        opp_cp = engine.analyse(board, chess.engine.Limit(depth=10))["score"].relative.score(mate_score=10000)
        board.pop()
        loss_cp = opp_cp + base_cp
        if loss_cp < min_loss:
            min_loss = loss_cp
            best_fallback = move
        if loss_cp <= MAX_BLUNDER_LOSS_CP:
            safe_moves.append(move)
            safe_weights.append(prob)

    if safe_moves:
        return random.choices(safe_moves, weights=safe_weights, k=1)[0]
    return best_fallback


def ai_play_one_turn():
    board = state["board"]
    if board.is_game_over():
        return None

    ply = len(board.move_stack)
    if state["cooldown"] > 0:
        state["cooldown"] -= 1

    # 如果处于玩家走对的动态链中，强制走引擎最顽强防守
    if state["forced_defense_uci"] is not None:
        mv = chess.Move.from_uci(state["forced_defense_uci"])
        state["forced_defense_uci"] = None
        if mv in board.legal_moves:
            san = board.san(mv)
            board.push(mv)
            state["san_history"].append(san)
            return san

    # 开局谱
    if ply < OPENING_PLIES:
        try:
            mv = book_reader.weighted_choice(board).move
            san = board.san(mv)
            board.push(mv)
            state["san_history"].append(san)
            return san
        except IndexError:
            pass

    target_elo = state["target_elo"]
    move_probs, _ = inference.inference_each(
        maia_model, prepared, board.fen(), elo_self=target_elo, elo_oppo=target_elo
    )
    base_cp = engine.analyse(board, chess.engine.Limit(depth=10))["score"].relative.score(mate_score=10000)

    if state["cooldown"] == 0 and check_dual_brain_eligible(board, base_cp):
        candidates = sorted(move_probs.items(), key=lambda x: x[1], reverse=True)[:TOP_K]
        for move_uci, prob in candidates:
            if prob < MIN_PROB:
                continue
            mv = chess.Move.from_uci(move_uci)
            board_before = board.copy()
            board.push(mv)
            ok, chain = extract_dynamic_chain(board, base_cp, max_steps=state["max_chain_steps"])
            board.pop()

            if ok:
                try:
                    tags = tag_with_lichess(
                        board_before,
                        mv,
                        chain["pv_moves"],
                        cp=chain["best_cp"],
                        puzzle_id=f"live_m{board_before.fullmove_number}",
                    )
                except Exception as e:
                    print(f"[警告] Lichess 打标失败，跳过此标签: {e}")
                    tags = ["tactic"]

                # 严格模式：如果禁用纯 hangingPiece，则必须带有真正的战术母题才豁免
                if not state["allow_hanging_piece"] and "hangingPiece" in tags:
                    has_real_motif = any(t in REAL_TACTICAL_MOTIFS for t in tags)
                    if not has_real_motif:
                        continue

                chain_fen_after_mistake = board_before.copy()
                chain_fen_after_mistake.push(mv)
                chain.update({
                    "move_number": board_before.fullmove_number,
                    "fen_after_mistake": chain_fen_after_mistake.fen(),
                    "ai_move_san": board_before.san(mv),
                    "ai_prob": round(prob, 4),
                    "themes": tags,
                    "player_moves_san": [],
                    "caught_steps": 0,
                    "completed": False,
                })
                state["active_chain"] = chain
                state["chain_pv_idx"] = 0
                state["cooldown"] = COOLDOWN_PLIES

                san = board.san(mv)
                board.push(mv)
                state["san_history"].append(san)
                return san

    mv = pick_safe_maia_move(board, move_probs, base_cp)
    san = board.san(mv)
    board.push(mv)
    state["san_history"].append(san)
    return san


# ===== API 请求体 =====
class NewGameReq(BaseModel):
    elo: int = 1500
    color: str = "w"
    max_chain_steps: int = 5
    allow_hanging_piece: bool = True


class MoveReq(BaseModel):
    uci: str


# ===== API 路由 =====
@app.get("/")
def serve_index():
    return FileResponse(INDEX_HTML)


@app.post("/api/new_game")
def new_game(req: NewGameReq):
    state["max_chain_steps"] = max(2, min(5, req.max_chain_steps))
    state["allow_hanging_piece"] = req.allow_hanging_piece
    state["board"] = chess.Board()
    state["player_color"] = chess.WHITE if req.color == "w" else chess.BLACK
    state["target_elo"] = req.elo
    state["cooldown"] = 0
    state["active_chain"] = None
    state["chain_pv_idx"] = 0
    state["forced_defense_uci"] = None
    state["review_log"] = []
    state["history"] = []
    state["san_history"] = []

    ai_move_san = None
    if state["player_color"] == chess.BLACK:
        ai_move_san = ai_play_one_turn()

    return {
        "fen": state["board"].fen(),
        "ai_move": ai_move_san,
        "san_history": state["san_history"],
        "game_over": state["board"].is_game_over(),
        "result": state["board"].result() if state["board"].is_game_over() else None,
    }


@app.post("/api/move")
def make_move(req: MoveReq):
    board = state["board"]
    if board.is_game_over():
        raise HTTPException(status_code=400, detail="对局已结束")

    try:
        user_move = chess.Move.from_uci(req.uci)
    except ValueError:
        raise HTTPException(status_code=400, detail="非法着法格式")

    if user_move not in board.legal_moves:
        raise HTTPException(status_code=400, detail="非法着法")

    # 保存悔棋快照
    state["history"].append({
        "board": board.copy(),
        "cooldown": state["cooldown"],
        "active_chain": state["active_chain"].copy() if state["active_chain"] else None,
        "chain_pv_idx": state["chain_pv_idx"],
        "forced_defense_uci": state["forced_defense_uci"],
        "review_log": [item.copy() for item in state["review_log"]],
        "san_history": list(state["san_history"]),
    })

    user_san = board.san(user_move)
    active = state["active_chain"]
    if active is not None and state["chain_pv_idx"] < len(active["pv_moves"]):
        expected = active["pv_moves"][state["chain_pv_idx"]]
        active["player_moves_san"].append(user_san)
        if user_move == expected:
            active["caught_steps"] += 1
            next_ai = state["chain_pv_idx"] + 1
            next_p = state["chain_pv_idx"] + 2
            if next_p < len(active["pv_moves"]) and next_ai < len(active["pv_moves"]):
                state["forced_defense_uci"] = active["pv_moves"][next_ai].uci()
                state["chain_pv_idx"] = next_p
            else:
                active["completed"] = True
                state["review_log"].append(active)
                state["active_chain"] = None
                state["chain_pv_idx"] = 0
        else:
            state["review_log"].append(active)
            state["active_chain"] = None
            state["chain_pv_idx"] = 0

    board.push(user_move)
    state["san_history"].append(user_san)

    ai_move_san = None
    if not board.is_game_over():
        ai_move_san = ai_play_one_turn()

    return {
        "fen": board.fen(),
        "user_move": user_san,
        "ai_move": ai_move_san,
        "san_history": state["san_history"],
        "game_over": board.is_game_over(),
        "result": board.result() if board.is_game_over() else None,
    }


@app.post("/api/undo")
def undo_move():
    if not state["history"]:
        raise HTTPException(status_code=400, detail="没有可悔棋的步骤")
    snap = state["history"].pop()
    state.update(snap)
    return {
        "fen": state["board"].fen(),
        "san_history": state["san_history"],
        "game_over": state["board"].is_game_over(),
    }


@app.get("/api/review")
def get_review():
    items = list(state["review_log"])
    if state["active_chain"] is not None:
        items.append(state["active_chain"])

    clean_items = []
    for it in items:
        clean_items.append({
            "move_number": it["move_number"],
            "fen_after_mistake": it["fen_after_mistake"],
            "ai_move_san": it["ai_move_san"],
            "ai_prob": it["ai_prob"],
            "steps": it["steps"],
            "swing_cp": it["swing_cp"],
            "pv_sans": it["pv_sans"],
            "themes": it["themes"],
            "caught_steps": it["caught_steps"],
            "completed": it["completed"],
            "player_moves_san": it["player_moves_san"],
        })
    return {"elo": state["target_elo"], "items": clean_items}


if __name__ == "__main__":
    try:
        uvicorn.run(app, host="127.0.0.1", port=8000)
    finally:
        book_reader.close()
        engine.quit()