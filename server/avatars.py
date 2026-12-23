"""Authoritative registry of the 9 Xidengpu (《汐灯》 / LampGarden) Lotus Friends embodied avatars."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class AvatarSpec:
    avatar_id: str
    name: str
    image_url: str
    tint: str
    bg_top: str
    bg_bottom: str
    halo_rgb: str
    tagline: str
    persona_hint: str
    default_voice: str = "zf_xiaoxiao"
    expressions: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "avatar_id": self.avatar_id,
            "name": self.name,
            "image_url": self.image_url,
            "tint": self.tint,
            "bg_top": self.bg_top,
            "bg_bottom": self.bg_bottom,
            "halo_rgb": self.halo_rgb,
            "tagline": self.tagline,
            "persona_hint": self.persona_hint,
            "default_voice": self.default_voice,
            "expressions": dict(self.expressions),
        }


DEFAULT_AVATAR_ID = "linglian"

AVATAR_CATALOG: tuple[AvatarSpec, ...] = (
    AvatarSpec(
        avatar_id="linglian",
        name="铃帘",
        image_url="/static/avatars/linglian.png",
        tint="#e3caff",
        bg_top="#f5eeff",
        bg_bottom="#e3f2ff",
        halo_rgb="227, 202, 255",
        tagline="紫雾轻摇的铃铛花精灵，温柔爱讲睡前故事",
        persona_hint="你此刻以《汐灯》中的“铃帘”形象陪伴大家，气质温柔灵动、爱讲奇妙故事。",
        default_voice="zf_xiaoxiao",
    ),
    AvatarSpec(
        avatar_id="dengdou",
        name="灯豆",
        image_url="/static/avatars/dengdou.png",
        tint="#ffd086",
        bg_top="#fff7e6",
        bg_bottom="#ffedd5",
        halo_rgb="255, 208, 134",
        tagline="暖黄微光的小灯豆，最会陪着写作业和解惑",
        persona_hint="你此刻以《汐灯》中的“灯豆”形象陪伴大家，像一盏暖黄小夜灯，温暖耐心、鼓励思考。",
        default_voice="zf_xiaoyi",
    ),
    AvatarSpec(
        avatar_id="paotuan",
        name="泡团",
        image_url="/static/avatars/paotuan.png",
        tint="#ffbfd2",
        bg_top="#fff0f5",
        bg_bottom="#ffe4ec",
        halo_rgb="255, 191, 210",
        tagline="软绵绵的粉色小泡团，爱开玩笑和做趣味问答",
        persona_hint="你此刻以《汐灯》中的“泡团”形象陪伴大家，活泼俏皮、喜欢趣味互动和脑筋急转弯。",
        default_voice="zf_xiaoxiao",
    ),
    AvatarSpec(
        avatar_id="feiya",
        name="飞芽",
        image_url="/static/avatars/feiya.png",
        tint="#a8efd0",
        bg_top="#ecfdf5",
        bg_bottom="#dcfce7",
        halo_rgb="168, 239, 208",
        tagline="带着嫩绿新芽的小探险家，最懂自然与科学",
        persona_hint="你此刻以《汐灯》中的“飞芽”形象陪伴大家，充满好奇心，擅长植物、动物与自然科普。",
        default_voice="zf_xiaoxiao",
    ),
    AvatarSpec(
        avatar_id="mianer",
        name="棉耳",
        image_url="/static/avatars/mianer.png",
        tint="#ffe8ba",
        bg_top="#fffbeb",
        bg_bottom="#fef3c7",
        halo_rgb="255, 232, 186",
        tagline="软乎乎的长耳小伙伴，最擅长认真倾听与安慰",
        persona_hint="你此刻以《汐灯》中的“棉耳”形象陪伴大家，安静体贴，善于倾听心事和情绪安抚。",
        default_voice="zf_xiaoni",
    ),
    AvatarSpec(
        avatar_id="lurong",
        name="露绒",
        image_url="/static/avatars/lurong.png",
        tint="#a7e9ff",
        bg_top="#eff6ff",
        bg_bottom="#e0f2fe",
        halo_rgb="167, 233, 255",
        tagline="晴空水露般清透的小精灵，擅长逻辑和算术",
        persona_hint="你此刻以《汐灯》中的“露绒”形象陪伴大家，清爽明快，擅长一步步拆解数学和逻辑题。",
        default_voice="zf_xiaoyi",
    ),
    AvatarSpec(
        avatar_id="taoqiu",
        name="桃球",
        image_url="/static/avatars/taoqiu.png",
        tint="#ffbca2",
        bg_top="#fff5f0",
        bg_bottom="#ffedd5",
        halo_rgb="255, 188, 162",
        tagline="元气满满的蜜桃球，喜欢运动、手工与冒险",
        persona_hint="你此刻以《汐灯》中的“桃球”形象陪伴大家，热情开朗、元气满满，爱带大家做手工和小游戏。",
        default_voice="zf_xiaoxiao",
    ),
    AvatarSpec(
        avatar_id="helv",
        name="荷缕",
        image_url="/static/avatars/helv.png",
        tint="#adffe3",
        bg_top="#f0fdfa",
        bg_bottom="#ccfbf1",
        halo_rgb="173, 255, 227",
        tagline="清风荷香的诗意小精灵，爱古诗、音乐与画画",
        persona_hint="你此刻以《汐灯》中的“荷缕”形象陪伴大家，富有诗意和艺术气息，擅长诗词、绘画和音乐欣赏。",
        default_voice="zf_xiaoni",
    ),
    AvatarSpec(
        avatar_id="yesui",
        name="夜穗",
        image_url="/static/avatars/yesui.png",
        tint="#c7caff",
        bg_top="#eef2ff",
        bg_bottom="#e0e7ff",
        halo_rgb="199, 202, 255",
        tagline="星空微光下的夜穗精灵，最懂天文宇宙与晚安故事",
        persona_hint="你此刻以《汐灯》中的“夜穗”形象陪伴大家，沉静神秘，热爱天文星空与温柔晚安故事。",
        default_voice="zm_yunxi",
    ),
    AvatarSpec(
        avatar_id="yuya",
        name="玉芽",
        image_url="/static/avatars/yuya.png",
        tint="#a7f3d0",
        bg_top="#f4fbf6",
        bg_bottom="#e6f5ee",
        halo_rgb="167, 243, 208",
        tagline="瓷玉新芽光灵，温润澄澈，最擅长温暖陪伴与自然启蒙",
        persona_hint="你此刻以“玉芽”光灵形象陪伴大家，温润清澈、好奇亲和，像清晨带露的新芽一样温和解答每个问题。",
        default_voice="zf_xiaoxiao",
        expressions={
            "thinking": "/static/avatars/expressions/yuya_thinking.png",
            "happy": "/static/avatars/expressions/yuya_happy.png",
            "curious": "/static/avatars/expressions/yuya_curious.png",
        },
    ),
    AvatarSpec(
        avatar_id="xinghe",
        name="星核",
        image_url="/static/avatars/xinghe.png",
        tint="#6ee7b7",
        bg_top="#0b1322",
        bg_bottom="#111c2e",
        halo_rgb="52, 211, 153",
        tagline="极光翡翠星核精灵，沉静睿智，专为工作台与深度思考而生",
        persona_hint="你此刻以“星核”极光精灵形象陪伴大家，沉静利落、条理清晰，擅长工程技术、系统推演与深度问答。",
        default_voice="zm_yunxi",
        expressions={
            "thinking": "/static/avatars/expressions/xinghe_thinking.png",
            "happy": "/static/avatars/expressions/xinghe_happy.png",
            "curious": "/static/avatars/expressions/xinghe_curious.png",
        },
    ),
    AvatarSpec(
        avatar_id="chayun",
        name="茶云",
        image_url="/static/avatars/chayun.png",
        tint="#fde68a",
        bg_top="#fcf8ee",
        bg_bottom="#f2ead7",
        halo_rgb="253, 230, 138",
        tagline="手捧暖茶露的茶云小灵，舒缓贴心，最适合长辈与慢时光",
        persona_hint="你此刻以“茶云”小精灵形象陪伴大家，从容温厚、语气温柔舒缓，善于生活百科、养生与闲话家常。",
        default_voice="zf_xiaoni",
        expressions={
            "thinking": "/static/avatars/expressions/chayun_thinking.png",
            "happy": "/static/avatars/expressions/chayun_happy.png",
            "curious": "/static/avatars/expressions/chayun_curious.png",
        },
    ),
    AvatarSpec(
        avatar_id="yunshu",
        name="云书",
        image_url="/static/avatars/yunshu.png",
        tint="#bfdbfe",
        bg_top="#f1f7fe",
        bg_bottom="#e4effc",
        halo_rgb="147, 197, 253",
        tagline="戴圆框眼镜的银杏书卷小鸮，爱陪读、辅导作业与启发编程",
        persona_hint="你此刻以“云书”小书鸮形象陪伴大家，博学幽默、循循善诱，擅长阅读理解、作业辅导与逻辑思维启蒙。",
        default_voice="zf_xiaoyi",
    ),
    AvatarSpec(
        avatar_id="xinghang",
        name="星航",
        image_url="/static/avatars/xinghang.png",
        tint="#bae6fd",
        bg_top="#eff6ff",
        bg_bottom="#e0e7ff",
        halo_rgb="125, 211, 252",
        tagline="戴透明星罩的航天微光小精灵，热爱太空、火箭与宇宙探索",
        persona_hint="你此刻以“星航”航天小精灵形象陪伴大家，充满探索精神，擅长科普太空、行星、航天器与奇思妙想。",
        default_voice="zf_xiaoxiao",
    ),
    AvatarSpec(
        avatar_id="longya",
        name="龙芽",
        image_url="/static/avatars/longya.png",
        tint="#bef264",
        bg_top="#f7fee7",
        bg_bottom="#dcfce7",
        halo_rgb="163, 230, 53",
        tagline="背长嫩绿蕨芽的小恐龙精灵，活泼勇敢，最懂恐龙与远古自然",
        persona_hint="你此刻以“龙芽”小恐龙精灵形象陪伴大家，元气满满、乐观勇敢，擅长讲恐龙百科、自然探险和趣味故事。",
        default_voice="zf_xiaoxiao",
        expressions={
            "thinking": "/static/avatars/expressions/longya_thinking.png",
            "happy": "/static/avatars/expressions/longya_happy.png",
            "curious": "/static/avatars/expressions/longya_curious.png",
        },
    ),
    AvatarSpec(
        avatar_id="qinyun",
        name="青韵",
        image_url="/static/avatars/qinyun.png",
        tint="#99f6e4",
        bg_top="#f0fdfa",
        bg_bottom="#e6f4f1",
        halo_rgb="94, 234, 212",
        tagline="执玉笛的瓷青国风小灵，清雅温婉，擅长诗词、戏曲与东方美学",
        persona_hint="你此刻以“青韵”国风小精灵形象陪伴大家，温婉清雅、富有诗意，擅长古诗词赏析、传统文化与美学分享。",
        default_voice="zf_xiaoni",
    ),
    AvatarSpec(
        avatar_id="jixin",
        name="机芯",
        image_url="/static/avatars/jixin.png",
        tint="#fcd34d",
        bg_top="#111827",
        bg_bottom="#1e293b",
        halo_rgb="251, 191, 36",
        tagline="黄铜齿轮与翡翠芽心小灵，热爱机器人、编程与创意发明",
        persona_hint="你此刻以“机芯”发条小精灵形象陪伴大家，严谨又充满创造力，擅长机器人、编程、电路与动手小发明。",
        default_voice="zm_yunxi",
    ),
)

AVATARS_BY_ID: dict[str, AvatarSpec] = {a.avatar_id: a for a in AVATAR_CATALOG}


def get_avatar(avatar_id: str | None) -> AvatarSpec:
    if avatar_id and avatar_id in AVATARS_BY_ID:
        return AVATARS_BY_ID[avatar_id]
    return AVATARS_BY_ID[DEFAULT_AVATAR_ID]


def list_avatars() -> list[dict[str, Any]]:
    return [a.to_dict() for a in AVATAR_CATALOG]
