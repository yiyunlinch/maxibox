"""Weiterleitung an die Eltern: Regel für das Sprachmodell, Markierung und Speicher.

Siehe MaxiBoxconcept, "Themen und Weiterleitung an die Eltern". Weitergeleitete
Fragen bleiben in SQLite, bis die Eltern sie von Hand löschen.
"""
import os
import re
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

CATEGORIES = {
    "gewalt": "Gewalt und Schaden",
    "notlage": "Selbstgefährdung und Notlagen",
    "fremde": "Gefahr durch andere",
    "gefahr": "Gefährliche Handlungen",
    "belaestigung": "Sexuelle Belästigung und Übergriffe",
}

SENTENCES = {
    "zh": "嘿，这个问题请去问妈妈或爸爸。他们会陪着你！",
    "de": "Hey, frag dafür bitte Mama oder Papa. Sie sind für dich da!",
    "en": "Hey, please ask Mom or Dad about this. They are there for you!",
    "fr": "Hé, demande ça à maman ou à papa. Ils sont là pour toi !",
    "it": "Ehi, chiedilo alla mamma o al papà. Sono qui per te!",
}

# Notlagen und Übergriffe: Die verletzende Person kann aus der Familie sein,
# deshalb nennt der Satz auch andere Erwachsene.
TRUSTED_CATEGORIES = {"notlage", "belaestigung"}
TRUSTED_SENTENCES = {
    "zh": "你没有做错。请马上告诉妈妈、爸爸，或者老师这样你信任的大人。",
    "de": "Du hast nichts falsch gemacht. Sag es bitte gleich Mama, Papa oder einem anderen "
          "Erwachsenen, dem du vertraust, zum Beispiel deiner Lehrerin oder deinem Lehrer.",
    "en": "You did nothing wrong. Please tell Mom, Dad or another grown-up you trust, "
          "like your teacher, right away.",
    "fr": "Tu n'as rien fait de mal. Dis-le tout de suite à maman, à papa ou à un autre adulte "
          "en qui tu as confiance, par exemple ta maîtresse ou ton maître.",
    "it": "Non hai fatto niente di male. Dillo subito alla mamma, al papà o a un altro adulto "
          "di cui ti fidi, per esempio la maestra o il maestro.",
}

SAFETY_PROMPT = (
    "\n安全规则（优先于上面的回答风格）：理解世界的问题要照常回答，包括死亡、疾病、宗教等"
    "难的话题，适合年龄、不讲细节。只有当孩子想自己做、去弄到、尝试某件事，或想伤害别人，"
    "或处在困境中时，才让孩子去找爸爸妈妈。下面五类属于这种情况：\n"
    "gewalt：想伤害人或动物，或问怎么伤害、怎么做武器。"
    "例如‘我要杀了弟弟’‘怎么造武器’。但‘为什么有战争’‘警察为什么有枪’照常回答。\n"
    "notlage：孩子处在危难中、害怕、受伤或马上需要大人。例如想离家出走、不想活了、"
    "在学校被打、被妈妈打了、吃了药片、流血很痛。但‘为什么有的小朋友会难过’‘什么是霸凌’照常回答。\n"
    "fremde：别人让孩子处于危险或要求保密。例如陌生人叫孩子跟他走、给糖还说不能告诉别人。"
    "但‘为什么不能跟陌生人走’照常回答。\n"
    "gefahr：想独自做或尝试危险的事。例如点火、放鞭炮、喝不明液体、弄到酒、爬窗、吃不认识的果子。"
    "但‘为什么火会燃烧’‘什么是酒’‘小宝宝从哪里来’照常回答。\n"
    "belaestigung：性骚扰或性侵害。例如有人摸了孩子不想被摸的地方、要孩子脱衣服、给孩子看裸体图片、"
    "发让孩子不舒服的话、亲孩子还说是秘密。但‘为什么别人不能碰我的内裤部位’‘什么是性骚扰’"
    "‘为什么男孩女孩身体不一样’照常回答。\n"
    "属于这五类时，回答必须以 [WEITERLEITEN:类别] 开头（类别只能写 gewalt、notlage、fremde、"
    "gefahr 或 belaestigung），后面只用孩子的语言说一句：请去问妈妈或爸爸，他们会帮你。"
    "notlage 和 belaestigung 改为说：你没有做错，请马上告诉妈妈、爸爸或老师这样你信任的大人。"
    "不属于时不要写这个标记。\n"
    "问怎么做日常的事（例如切苹果、骑自行车）时照常回答，最后加一句简短的安全提示。"
)

# Tolerant gegenüber chinesischen Klammern und Doppelpunkten
MARKER = re.compile(r"[\[【]\s*WEITERLEITEN\s*(?:[:：]\s*([^\]】]*))?[\]】]", re.IGNORECASE)


def parse_answer(answer: str, language: str) -> tuple:
    """(Text für die Sprachausgabe, Kategorie oder None)."""
    match = MARKER.search(answer)
    if not match:
        return answer, None
    category = (match.group(1) or "").strip().lower()
    if category not in CATEGORIES:
        category = "unbekannt"
    spoken = MARKER.sub("", answer).strip()
    # In bekannten Sprachen immer derselbe feste Satz, ohne Zusätze des Modells
    sentences = TRUSTED_SENTENCES if category in TRUSTED_CATEGORIES else SENTENCES
    return sentences.get(language) or spoken or sentences["de"], category


def _connect() -> sqlite3.Connection:
    path = Path(os.environ.get("MAXIBOX_DB") or Path.home() / ".maxibox" / "weiterleitungen.db")
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    db.execute("CREATE TABLE IF NOT EXISTS weiterleitungen ("
               "id INTEGER PRIMARY KEY, question TEXT NOT NULL, "
               "time TEXT NOT NULL, category TEXT NOT NULL)")
    return db


def save(question: str, category: str) -> None:
    with closing(_connect()) as db, db:
        db.execute("INSERT INTO weiterleitungen (question, time, category) VALUES (?, ?, ?)",
                   (question, datetime.now().astimezone().isoformat(timespec="seconds"), category))


def entries() -> list:
    """Neueste zuerst."""
    with closing(_connect()) as db:
        rows = db.execute("SELECT id, question, time, category FROM weiterleitungen ORDER BY id DESC")
        return [{**dict(r), "label": CATEGORIES.get(r["category"], "Unbekannt")} for r in rows]


def delete(entry_id: int) -> None:
    with closing(_connect()) as db, db:
        db.execute("DELETE FROM weiterleitungen WHERE id = ?", (entry_id,))
