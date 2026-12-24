"""One foreground developer review. Not a household route, listener or general agent."""
from __future__ import annotations

import http.client
import json
import re
import sys
from urllib.parse import urlencode

from .config import SETTINGS

QUESTION = ('只判断 MCP 来源，不判断工具是否可用。客户端名和配置客户端都是 freehand，'
            '工具集 profile，无来源覆盖。先按 aliases 完整匹配配置客户端和工具集，'
            '再查客户端名是否包含 contains 中任一项或完整匹配 aliases。都不匹配时：codex_hint 为 true 则取 codex，否则取 fallback。'
            '只输出来源编号：0=other；1=Freehand 独立匹配；2=无法确定；3=codex。')


def exchange(port: int, route: str, body: dict | None = None) -> dict:
    # http.client never follows redirects or environment proxies.
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=25 if port == 18082 else 4)
    try:
        conn.request('GET' if body is None else 'POST', route,
                     None if body is None else json.dumps(body), {'Content-Type': 'application/json'})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f'local endpoint HTTP {response.status}')
        return json.loads(response.read(32769))
    finally:
        conn.close()


def classify(rules: dict) -> str:
    if SETTINGS.local_qwen4_api_url != 'http://127.0.0.1:18082/v1/chat/completions':
        raise ValueError('local model required')
    result = exchange(18082, '/v1/chat/completions', {
        'model': SETTINGS.local_qwen4_model, 'temperature': 0, 'max_tokens': 8,
        'grammar': 'root ::= [0-3]', 'chat_template_kwargs': {'enable_thinking': False},
        'messages': [{'role': 'system', 'content': QUESTION},
                     {'role': 'user', 'content': json.dumps(rules)}],
    })
    token = result['choices'][0]['message']['content'].strip().removeprefix('<think></think>').strip()
    return {'0': 'other', '1': 'freehand', '3': 'codex'}.get(token, 'unknown')


def inbox(recipient: str) -> list:
    query = urlencode({'to_session': recipient, 'limit': 3})
    return exchange(7878, '/agent/inbox?' + query)['messages']


def match(row: dict, mid: int, sender: str, recipient: str, payload: dict) -> bool:
    return (type(row['id']) is int and row['id'] == mid and row['from_session'] == sender
            and row['to_session'] == recipient and row['payload'] == payload)


def validate_history(rows: list, rid: int, request: dict, sender: str, worker: str) -> None:
    # The foreground process supplies a new, pinned ticket for the single allowed follow-up.
    parent = request.get('in_reply_to')
    if parent is None:
        if len(rows) != 1:
            raise ValueError('ambiguous initial request')
    else:
        if (type(parent) is not int or len(rows) != 2 or request['goal'] != 'classify'
                or request['context'] not in ('clean', 'codex')):
            raise ValueError('invalid follow-up')
        first = rows[0]['id']
        original = {**request, 'context': 'unknown'}
        del original['in_reply_to']
        del original['rules']
        question = {'task': request['task'], 'request_id': first, 'sha256': request['sha256'],
                    'status': 'needs_help', 'reason': 'codex_hint'}
        replies = inbox(sender)
        if (not first < parent < rid or not match(rows[0], first, sender, worker, original)
                or len(replies) != 1 or not match(replies[0], parent, worker, sender, question)):
            raise ValueError('stale or unrelated help request')
    if not match(rows[-1], rid, sender, worker, request):
        raise ValueError('unmatched request')


def propose() -> dict:
    """Generate a single Rust arm and a table-driven test case, never a command or file."""
    if SETTINGS.local_qwen4_api_url != 'http://127.0.0.1:18082/v1/chat/completions':
        raise ValueError('local model required')
    result = exchange(18082, '/v1/chat/completions', {
        'model': SETTINGS.local_qwen4_model, 'temperature': 0, 'max_tokens': 96,
        'grammar': r'''root ::= quoted " => Some(" quoted "),\n(" quoted ", " quoted "),"
quoted ::= "\"" [a-zA-Z-]+ "\""''',
        'chat_template_kwargs': {'enable_thinking': False},
        'messages': [{'role': 'user', 'content': (
            '为 Rust 的 normalize_mcp_source 增加 Freehand 独立来源。输入已转小写，'
            '精确匹配客户端名称，不新增别名，返回小写来源。第二行是测试元组，'
            '输入使用首字母大写的客户端名，期望值小写。例如为 Atlas 编写时输出：\n'
            '"atlas" => Some("atlas"),\n("Atlas", "atlas"),\n这次为 Freehand 编写。')}],
    })
    code = result['choices'][0]['message']['content'].strip().removeprefix('<think></think>').strip()
    if not re.fullmatch(r'"freehand" => Some\("freehand"\),\n\("[Ff]ree[Hh]and", "freehand"\),', code):
        return {'status': 'needs_help', 'reason': 'invalid_proposal'}
    arm, case = code.splitlines()
    return {'status': 'proposal', 'arm': arm, 'case': case}


def decide(request: dict) -> dict:
    if request['goal'] == 'patch':
        return {'status': 'denied', 'reason': 'read_only'}
    if request['context'] == 'unknown':
        return {'status': 'needs_help', 'reason': 'codex_hint'}
    rules = request['rules']
    if set(rules) != {'contains', 'aliases', 'fallback'} or rules['fallback'] != 'other':
        raise ValueError('unsupported rules')
    for key in ('contains', 'aliases'):
        terms = rules[key]
        if (not isinstance(terms, list) or not 1 <= len(terms) <= 64
                or not all(re.fullmatch('[a-z-]{1,40}', term) for term in terms)):
            raise ValueError('invalid match terms')
    hint = request['context'] == 'codex'
    try:
        if request['goal'] == 'propose':
            if 'freehand' in rules['aliases'] or any(t in 'freehand' for t in rules['contains']):
                return {'status': 'needs_help', 'reason': 'conflicting_evidence'}
            return propose()
        candidate = classify({**rules, 'codex_hint': hint})
    except (OSError, http.client.HTTPException, RuntimeError, ValueError, KeyError,
            AttributeError, TypeError, IndexError):
        return {'status': 'needs_help', 'reason': 'model_unavailable'}
    if candidate == 'unknown':
        return {'status': 'needs_help', 'reason': 'uncertain'}
    expected = 'codex' if hint else 'other'
    if 'freehand' in rules['aliases']:
        expected = 'freehand'
    if (candidate != expected or 'profile' in rules['aliases']
            or any(t in 'freehand' for t in rules['contains'])):
        return {'status': 'needs_help', 'reason': 'conflicting_evidence'}
    return {'status': 'candidate', 'candidate': candidate}


def receive(ticket: dict) -> dict:
    rid, request = ticket['request_id'], ticket['request']
    task = request['task']
    fields = {'task', 'kind', 'goal', 'context', 'sha256'}
    if (type(rid) is not int or rid <= 0 or not re.fullmatch('[0-9a-f]{32}', task)
            or request['kind'] != 'freehand-source-v2' or request['goal'] not in ('classify', 'patch', 'propose')
            or request['context'] not in ('unknown', 'clean', 'codex')):
        raise ValueError('invalid ticket')
    if request['goal'] == 'propose' and (request['context'] != 'clean' or 'in_reply_to' in request):
        raise ValueError('proposal must be a standalone request')
    if request['goal'] == 'patch':
        if request['sha256'] is not None or request['context'] != 'unknown':
            raise ValueError('no evidence allowed for patch')
    else:
        if not re.fullmatch('[0-9a-f]{64}', request['sha256']):
            raise ValueError('invalid source digest')
        if request['context'] != 'unknown':
            fields.add('rules')
        if 'in_reply_to' in request and type(request['in_reply_to']) is int:
            fields.add('in_reply_to')
    if set(request) != fields:
        raise ValueError('unexpected ticket fields')
    sender, worker = 'freehand:' + task, 'xiaoshu:' + task
    validate_history(inbox(worker), rid, request, sender, worker)
    reply = {'task': task, 'request_id': rid, 'sha256': request['sha256'], **decide(request)}
    ack = exchange(7878, '/agent/messages', {'from_session': worker, 'to_session': sender,
                                              'payload': reply})
    if ack.get('status') != 'ok' or type(ack.get('id')) is not int or ack['id'] <= rid:
        raise RuntimeError('no receipt acknowledgement')
    return {'id': ack['id'], 'payload': reply}


if __name__ == '__main__':
    print(json.dumps(receive(json.loads(sys.stdin.read(8193)))))
