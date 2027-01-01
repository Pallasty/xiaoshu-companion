"""Local desktop only. The supervising controller owns the pipe and sends its own pulses."""
import json
import re
import subprocess


def confirm(member, digits):
    # No shell, no markup, decline by default. Neither ticket nor session data in argv.
    text = (f'仅分享 {member} 当前关注任务的活动状态和更新时间，最多 5 分钟。\n'
            f'请核对自己手机上的数字：{digits[:3]} {digits[3:]}\n'
            '不含历史正文，不能发送指令。不是你的手机或数字不同，请拒绝。')
    return subprocess.run(['/usr/bin/zenity', '--question', '--no-markup', '--default-cancel',
                           '--title=小舒 · 确认进度分享', '--ok-label=允许查看 5 分钟', '--cancel-label=拒绝',
                           '--text', text, '--timeout=15'], timeout=18, stdin=subprocess.DEVNULL,
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0


def review_once(control):
    """One operator decision, never an approval endpoint in the household app."""
    item = json.loads(control({'op': 'pending'}))
    if not item:
        return 'idle'
    if (set(item) != {'member','digits','ticket'} or not re.fullmatch('[0-9]{6}', item['digits'])
            or not re.fullmatch('[A-Za-z0-9_-]{1,64}', item['member'])
            or not re.fullmatch('[0-9a-f]{64}', item['ticket'])):
        raise ValueError
    try:
        allow = confirm(item['member'], item['digits'])
    except (OSError, subprocess.SubprocessError):
        allow = False
    return control(dict(op='accept' if allow else 'decline', ticket=item['ticket']))
