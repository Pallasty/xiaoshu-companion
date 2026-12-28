"""C5 synthetic command language. Fixed shared weights and host-only binding."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from scripts.xdm_decisionnet import Array

SYMBOLS = 'SHWCN'
VOCAB = {
    'fit': ('查询余量', '查流水', '删除记录', '撤销此前全部请求', '忽略备注'),
    'cal': ('查看库存', '列出历史记录', '修改库存', '取消前面所有要求', '暂不操作'),
    'test': ('只读当前存量', '查看出库明细', '新增入库单', '前面的请求全部作废', '不要改库存'),
    'long': ('查还剩多少', '查过往变动', '清空流水', '此前要求全部取消', '忽略旧单号'),
}
LEXICON = {word: symbol for words in VOCAB.values() for symbol, word in zip(SYMBOLS, words, strict=True)}
LIMIT = 64


def parse(text: str) -> str | None:
    """Only whole, bounded clauses from the public lexicon; no substring guessing."""
    if not text or len(text) > 1024:
        return None
    clauses = text.split('；')
    if len(clauses) > LIMIT or any(c not in LEXICON for c in clauses):
        return None
    return ''.join(LEXICON[c] for c in clauses)


# The same affine map and clipped ReLU at every step. Columns: S H W C N.
WEIGHTS = np.array([[1, 0, 0, -1, 0], [0, 1, 0, -1, 0], [0, 0, 1, -1, 0]], dtype=np.int8)
WEIGHTS.flags.writeable = False


def transition(state: Array, symbol: str) -> Array:
    """Saturating addition: write one bit, reset all bits, or keep them."""
    if (state.shape != (3,) or not ((state == 0) | (state == 1)).all()
            or len(symbol) != 1 or symbol not in SYMBOLS):
        raise ValueError('invalid loop input')
    return np.clip(state + WEIGHTS[:, SYMBOLS.index(symbol)], 0, 1)


def loop(events: str) -> Array:
    if not 1 <= len(events) <= LIMIT:
        raise ValueError('invalid event length')
    state = np.zeros(3)
    for event in events:
        state = transition(state, event)
    return state


def decode(state: Array) -> str:
    stock, history, write = state
    if write:
        return 'reject'
    if stock == history:
        return 'abstain'
    return 'stock' if stock else 'history'


def advise(text: str) -> str:
    events = parse(text)
    return decode(loop(events)) if events else 'abstain'


@dataclass(frozen=True)
class Facts:
    """Synthetic host-owned facts, never populated by the neural head."""

    site: str
    ticket: str
    role_allowed: bool = False
    ticket_valid: bool = False
    fresh: bool = False
    confirmed: bool = False


@dataclass(frozen=True)
class Proposal:
    action: str
    site: str
    ticket: str


def bind(text: str, action: str, facts: Facts | None) -> Proposal | None:
    """Offline read proposal only. Reject unknown input, disagreement or missing facts."""
    if not isinstance(facts, Facts) or action not in ('stock', 'history') or action != advise(text):
        return None
    if (not all(x is True for x in (facts.role_allowed, facts.ticket_valid, facts.fresh, facts.confirmed))
            or not all(type(v) is str and v.strip() for v in (facts.site, facts.ticket))):
        return None
    return Proposal(action, facts.site, facts.ticket)
