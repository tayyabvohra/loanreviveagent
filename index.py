"""
Voice agent for recovering drop off loan leads.

Flow: CRM -> call rules -> scheduler -> phone -> conversation loop
(VAD, Whisper, Qwen3, guardrails, Piper, barge in) -> recording,
summary, write back, dashboard, human handoff.

Runs fully local. The phone is your mic and speakers for now, and the
CRM is a SQLite file. Both sit behind small classes so they can be
swapped for Asterisk and LeadSquared later.

Usage:
    python voice_agent.py seed          add demo leads
    python voice_agent.py run           call every lead that is due
    python voice_agent.py run --any-time   ignore calling hours
    python voice_agent.py dashboard     build dashboard.html
"""

import argparse
import html
import json
import queue
import re
import sqlite3
import time
import wave
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import ollama
import sounddevice as sd
from faster_whisper import WhisperModel

try:
    from piper_tts import PiperVoice
except ImportError:
    from piper import PiperVoice


BASE_DIR = Path(__file__).resolve().parent


@dataclass
class Settings:
    llm_model: str = "qwen3:1.7b"
    whisper_size: str = "base.en"
    voice_name: str = "en_US-lessac-medium"
    agent_name: str = "Sara"
    company: str = "the loan team"

    db_path: Path = BASE_DIR / "agent.db"
    calls_dir: Path = BASE_DIR / "calls"
    dashboard_path: Path = BASE_DIR / "dashboard.html"

    max_attempts: int = 3
    retry_after_hours: int = 4
    calling_hours: tuple = (9, 20)
    max_turns: int = 12

    sample_rate: int = 16000
    block_ms: int = 30
    silence_end_ms: int = 800
    wait_for_speech_s: float = 8.0
    max_utterance_s: float = 20.0
    barge_in: bool = True
    barge_in_ms: int = 150


CFG = Settings()

GOODBYE_WORDS = ("bye", "goodbye", "not interested", "stop calling", "don't call")
HUMAN_WORDS = ("human", "real person", "manager", "supervisor", "complaint", "officer")
END_TAG = "<END>"


def now():
    return datetime.now().replace(microsecond=0)


def stamp(dt):
    return dt.isoformat(sep=" ") if dt else None


def parse_stamp(value):
    return datetime.fromisoformat(value) if value else None


# ---------------------------------------------------------------- CRM

class LocalCRM:
    """SQLite stand in for LeadSquared. Same three calls a real adapter needs."""

    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS leads (
                id INTEGER PRIMARY KEY,
                name TEXT, phone TEXT, product TEXT, amount INTEGER, stage TEXT,
                status TEXT DEFAULT 'new',
                attempts INTEGER DEFAULT 0,
                last_call_at TEXT, next_call_at TEXT
            );
            CREATE TABLE IF NOT EXISTS calls (
                id INTEGER PRIMARY KEY,
                lead_id INTEGER, started_at TEXT, ended_at TEXT,
                outcome TEXT, reason TEXT, callback_date TEXT,
                needs_human INTEGER, summary TEXT,
                transcript_path TEXT, audio_path TEXT
            );
            """
        )

    def seed(self):
        demo = [
            ("Ali Raza", "+92 300 0000001", "Personal loan", 250000, "Document upload"),
            ("Sana Khan", "+92 300 0000002", "Car loan", 1800000, "Income details"),
            ("Usman Tariq", "+92 300 0000003", "Business loan", 900000, "Bank statement"),
        ]
        self.db.executemany(
            "INSERT INTO leads (name, phone, product, amount, stage) VALUES (?, ?, ?, ?, ?)", demo
        )
        self.db.commit()
        return len(demo)

    def open_leads(self):
        return self.db.execute(
            "SELECT * FROM leads WHERE status IN ('new', 'retry', 'callback') ORDER BY id"
        ).fetchall()

    def save_call(self, lead, call, status, next_call_at):
        self.db.execute(
            """INSERT INTO calls (lead_id, started_at, ended_at, outcome, reason, callback_date,
               needs_human, summary, transcript_path, audio_path)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                lead["id"], stamp(call.started_at), stamp(call.ended_at), call.outcome,
                call.reason, call.callback_date, int(call.needs_human), call.summary,
                str(call.transcript_path or ""), str(call.audio_path or ""),
            ),
        )
        self.db.execute(
            "UPDATE leads SET status = ?, attempts = attempts + 1, last_call_at = ?, next_call_at = ? WHERE id = ?",
            (status, stamp(call.ended_at), stamp(next_call_at), lead["id"]),
        )
        self.db.commit()


# ---------------------------------------------------------- rules + queue

class CallRules:
    def __init__(self, settings, any_time=False):
        self.s = settings
        self.any_time = any_time

    def in_calling_hours(self, at):
        start, end = self.s.calling_hours
        return self.any_time or start <= at.hour < end

    def is_due(self, lead, at):
        if lead["attempts"] >= self.s.max_attempts:
            return False
        next_at = parse_stamp(lead["next_call_at"])
        return next_at is None or next_at <= at

    def next_status(self, lead, call):
        """Returns (status, next_call_at) after a call."""
        attempts = lead["attempts"] + 1
        if call.needs_human:
            return "handoff", None
        if call.outcome == "will_complete":
            return "converted", None
        if call.outcome == "not_interested":
            return "not_interested", None
        if call.outcome == "callback":
            when = parse_callback(call.callback_date) or now() + timedelta(days=1)
            return "callback", when
        if attempts >= self.s.max_attempts:
            return "exhausted", None
        return "retry", now() + timedelta(hours=self.s.retry_after_hours)


def parse_callback(text):
    if not text:
        return None
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            return datetime.strptime(text.strip(), fmt)
        except ValueError:
            continue
    return None


class Scheduler:
    def __init__(self, crm, rules):
        self.crm = crm
        self.rules = rules

    def due_leads(self):
        at = now()
        if not self.rules.in_calling_hours(at):
            return []
        return [lead for lead in self.crm.open_leads() if self.rules.is_due(lead, at)]


# ---------------------------------------------------------------- audio

def rms(block):
    return float(np.sqrt(np.mean(np.square(block)))) if block.size else 0.0


class Microphone:
    """One input stream for the whole call, so we can hear the customer while the agent talks."""

    def __init__(self, settings):
        self.s = settings
        self.block = int(settings.sample_rate * settings.block_ms / 1000)
        self.blocks = queue.Queue()
        self.stream = None
        self.threshold = 0.015

    def _on_audio(self, indata, frames, time_info, status):
        self.blocks.put(indata[:, 0].copy())

    def __enter__(self):
        self.stream = sd.InputStream(
            samplerate=self.s.sample_rate, channels=1, dtype="float32",
            blocksize=self.block, callback=self._on_audio,
        )
        self.stream.start()
        return self

    def __exit__(self, *exc):
        self.stream.stop()
        self.stream.close()

    def read(self, timeout=0.5):
        try:
            return self.blocks.get(timeout=timeout)
        except queue.Empty:
            return None

    def flush(self):
        while not self.blocks.empty():
            self.blocks.get_nowait()

    def calibrate(self, seconds=1.0):
        self.flush()
        levels = []
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            block = self.read()
            if block is not None:
                levels.append(rms(block))
        noise = float(np.median(levels)) if levels else 0.005
        self.threshold = max(0.01, noise * 3)
        return self.threshold


def listen_turn(mic, settings, carry=None):
    """Waits for the customer to speak and returns the audio once they go quiet."""
    pre_roll = int(300 / settings.block_ms)
    silence_needed = int(settings.silence_end_ms / settings.block_ms)
    max_blocks = int(settings.max_utterance_s * 1000 / settings.block_ms)

    history = []
    speech = list(carry or [])
    started = bool(speech)
    loud_run = 0
    quiet_run = 0
    deadline = time.monotonic() + settings.wait_for_speech_s

    while True:
        block = mic.read()
        if block is None:
            if not started and time.monotonic() > deadline:
                return None
            continue

        loud = rms(block) > mic.threshold
        if not started:
            history = (history + [block])[-pre_roll:]
            loud_run = loud_run + 1 if loud else 0
            if loud_run >= 3:
                started = True
                speech = history[:]
            elif time.monotonic() > deadline:
                return None
            continue

        speech.append(block)
        quiet_run = 0 if loud else quiet_run + 1
        if quiet_run >= silence_needed or len(speech) >= max_blocks:
            return np.concatenate(speech)


class Speaker:
    def __init__(self, settings):
        self.s = settings
        model = BASE_DIR / f"{settings.voice_name}.onnx"
        config = BASE_DIR / f"{settings.voice_name}.onnx.json"
        if not (model.exists() and config.exists()):
            raise SystemExit(
                f"Voice files missing. Run: python -m piper.download_voices {settings.voice_name}"
            )
        self.voice = PiperVoice.load(str(model), config_path=str(config))

    def render(self, text):
        chunks = list(self.voice.synthesize(text))
        if not chunks:
            return np.zeros(0, dtype=np.int16), 22050
        return np.concatenate([c.audio_int16_array for c in chunks]), chunks[0].sample_rate

    def say(self, text, mic):
        """Plays the reply. Returns the customer's audio if they cut in, else None."""
        audio, rate = self.render(text)
        if not audio.size:
            return None
        mic.flush()
        sd.play(audio, samplerate=rate)
        ends_at = time.monotonic() + len(audio) / rate + 0.1

        needed = max(1, int(self.s.barge_in_ms / self.s.block_ms))
        loud_run = 0
        caught = []
        while time.monotonic() < ends_at:
            block = mic.read(timeout=0.05)
            if block is None or not self.s.barge_in:
                continue
            if rms(block) > mic.threshold * 2:
                loud_run += 1
                caught.append(block)
                if loud_run >= needed:
                    sd.stop()
                    return caught
            else:
                loud_run = 0
                caught.clear()
        sd.stop()
        mic.flush()
        return None


# ------------------------------------------------------------- thinking

SAFE_REPLY = (
    "I can't confirm that on this call, but a loan officer can give you the exact details. "
    "Would you like me to arrange a callback?"
)

BLOCKED_PATTERNS = [
    r"\bguarantee[sd]?\b",
    r"\b100\s*%",
    r"\bdefinitely (be )?approved\b",
    r"\bapproved for sure\b",
    r"\bno credit check\b",
    r"\b\d+(\.\d+)?\s*%\s*(interest|rate|apr|markup)",
    r"\b(interest|rate|apr|markup)\D{0,15}\d+(\.\d+)?\s*%",
    r"\bi promise\b",
]


def check_reply(text):
    """Returns (safe_text, was_blocked)."""
    lowered = text.lower()
    for pattern in BLOCKED_PATTERNS:
        if re.search(pattern, lowered):
            return SAFE_REPLY, True
    return text, False


def build_prompt(settings, lead):
    return (
        f"You are {settings.agent_name}, a polite assistant calling from {settings.company}. "
        f"You are on a phone call with {lead['name']}, who started a {lead['product']} application "
        f"for {lead['amount']:,} rupees and stopped at the '{lead['stage']}' step. "
        "Find out why they stopped, help with simple questions and offer to help them finish. "
        "Never promise approval, never quote interest rates, never ask for passwords or card numbers. "
        "If they want a callback, ask for a day and time. "
        "Speak in English, at most 2 short sentences, no lists, no emojis. "
        f"When the call is clearly finished, say goodbye and end your reply with {END_TAG}."
    )


class Brain:
    def __init__(self, settings):
        self.s = settings
        self.options = {"num_ctx": 2048, "num_predict": 80, "temperature": 0.5}

    def warm_up(self):
        ollama.generate(model=self.s.llm_model, prompt="", keep_alive="30m")

    def reply(self, system_prompt, turns):
        messages = [{"role": "system", "content": system_prompt}] + turns[-8:]
        response = ollama.chat(
            model=self.s.llm_model, messages=messages, think=False,
            options=self.options, keep_alive="30m",
        )
        return response["message"]["content"].strip()

    def summarize(self, lead, transcript_text):
        prompt = (
            "Read this loan follow up call and answer in JSON with keys: "
            "outcome (one of will_complete, callback, not_interested, needs_help, unclear), "
            "reason (why they stopped, max 10 words), "
            "callback_date (YYYY-MM-DD HH:MM or empty), "
            "needs_human (true or false), "
            "summary (one sentence).\n"
            f"Today is {now():%Y-%m-%d %A}.\n\n{transcript_text}"
        )
        response = ollama.chat(
            model=self.s.llm_model,
            messages=[{"role": "user", "content": prompt}],
            think=False, format="json",
            options={"num_ctx": 4096, "num_predict": 200, "temperature": 0},
        )
        try:
            data = json.loads(response["message"]["content"])
        except (json.JSONDecodeError, TypeError):
            data = {}
        outcome = data.get("outcome", "unclear")
        if outcome not in ("will_complete", "callback", "not_interested", "needs_help", "unclear"):
            outcome = "unclear"
        return {
            "outcome": outcome,
            "reason": str(data.get("reason", "")).strip()[:120],
            "callback_date": str(data.get("callback_date", "") or "").strip(),
            "needs_human": bool(data.get("needs_human")) or outcome == "needs_help",
            "summary": str(data.get("summary", "")).strip()[:300],
        }


class Transcriber:
    def __init__(self, settings):
        self.model = WhisperModel(settings.whisper_size, device="cpu", compute_type="int8")

    def __call__(self, audio):
        if audio is None or audio.size < 8000:
            return ""
        segments, _ = self.model.transcribe(audio, language="en", vad_filter=True)
        return " ".join(s.text.strip() for s in segments).strip()


# ------------------------------------------------------------------ call

@dataclass
class CallResult:
    started_at: datetime = None
    ended_at: datetime = None
    answered: bool = True
    outcome: str = "unclear"
    reason: str = ""
    callback_date: str = ""
    needs_human: bool = False
    summary: str = ""
    transcript_path: Path = None
    audio_path: Path = None


class LocalPhone:
    """Mic and speakers acting as the phone line. Replace with an Asterisk/SIP bridge later."""

    def dial(self, lead):
        print(f"\nCalling {lead['name']} ({lead['phone']}) ...")
        answer = input("  Press Enter to answer, or type n for no answer: ").strip().lower()
        return answer != "n"


class CallRecorder:
    def __init__(self, folder, lead):
        folder.mkdir(parents=True, exist_ok=True)
        tag = f"{now():%Y%m%d_%H%M%S}_lead{lead['id']}"
        self.transcript_path = folder / f"{tag}.json"
        self.audio_path = folder / f"{tag}_customer.wav"
        self.lines = []
        self.audio = []

    def add(self, speaker, text, audio=None):
        self.lines.append({"time": stamp(now()), "speaker": speaker, "text": text})
        if audio is not None:
            self.audio.append(audio)

    def as_text(self):
        return "\n".join(f"{line['speaker']}: {line['text']}" for line in self.lines)

    def save(self):
        self.transcript_path.write_text(json.dumps(self.lines, indent=2), encoding="utf-8")
        if self.audio:
            pcm = (np.clip(np.concatenate(self.audio), -1, 1) * 32767).astype(np.int16)
            with wave.open(str(self.audio_path), "wb") as f:
                f.setnchannels(1)
                f.setsampwidth(2)
                f.setframerate(CFG.sample_rate)
                f.writeframes(pcm.tobytes())
        else:
            self.audio_path = None


class VoiceAgent:
    def __init__(self, settings):
        self.s = settings
        print("Loading models...")
        self.ears = Transcriber(settings)
        self.mouth = Speaker(settings)
        self.brain = Brain(settings)
        self.brain.warm_up()
        self.phone = LocalPhone()

    def call(self, lead):
        result = CallResult(started_at=now())
        if not self.phone.dial(lead):
            print("  No answer.")
            result.answered = False
            result.ended_at = now()
            result.reason = "no answer"
            return result

        recorder = CallRecorder(self.s.calls_dir, lead)
        prompt = build_prompt(self.s, lead)
        opening = (
            f"Hello {lead['name'].split()[0]}, this is {self.s.agent_name} from {self.s.company}. "
            f"I saw your {lead['product'].lower()} application stopped at {lead['stage'].lower()}. "
            "Is this a good time to talk?"
        )
        turns = [{"role": "assistant", "content": opening}]
        flagged = False

        with Microphone(self.s) as mic:
            level = mic.calibrate()
            print(f"  Mic ready (threshold {level:.3f}). Speak normally, the agent listens on its own.")
            self._agent_says(opening, recorder)
            carry = self.mouth.say(opening, mic)

            for _ in range(self.s.max_turns):
                audio = listen_turn(mic, self.s, carry)
                carry = None
                if audio is None:
                    line = "I can't hear you, I'll try again later. Goodbye."
                    self._agent_says(line, recorder)
                    self.mouth.say(line, mic)
                    break

                heard = self.ears(audio)
                if not heard:
                    continue
                print(f"  Customer: {heard}")
                recorder.add("customer", heard, audio)
                turns.append({"role": "user", "content": heard})

                lowered = heard.lower()
                if any(word in lowered for word in HUMAN_WORDS):
                    flagged = True
                    line = "Of course. I'll have a loan officer call you back shortly. Thank you."
                    self._agent_says(line, recorder)
                    self.mouth.say(line, mic)
                    break

                started = time.monotonic()
                raw = self.brain.reply(prompt, turns)
                finished = END_TAG in raw or any(word in lowered for word in GOODBYE_WORDS)
                text, blocked = check_reply(raw.replace(END_TAG, "").strip())
                if blocked:
                    print(f"  [guardrail] blocked: {raw}")
                turns.append({"role": "assistant", "content": text})
                self._agent_says(text, recorder, time.monotonic() - started)
                carry = self.mouth.say(text, mic)
                if carry:
                    print("  [customer cut in]")
                if finished:
                    break

        result.ended_at = now()
        recorder.save()
        result.transcript_path = recorder.transcript_path
        result.audio_path = recorder.audio_path

        if not any(line["speaker"] == "customer" for line in recorder.lines):
            result.reason = "no response"
            return result

        print("  Summarising call...")
        info = self.brain.summarize(lead, recorder.as_text())
        result.outcome = info["outcome"]
        result.reason = info["reason"]
        result.callback_date = info["callback_date"]
        result.summary = info["summary"]
        result.needs_human = info["needs_human"] or flagged
        return result

    @staticmethod
    def _agent_says(text, recorder, took=None):
        timing = f"  ({took:.1f}s)" if took is not None else ""
        print(f"  Agent: {text}{timing}")
        recorder.add("agent", text)


# ------------------------------------------------------------- dashboard

def build_dashboard(crm, path):
    leads = crm.db.execute("SELECT * FROM leads").fetchall()
    calls = crm.db.execute(
        """SELECT calls.*, leads.name FROM calls JOIN leads ON leads.id = calls.lead_id
           ORDER BY calls.id DESC LIMIT 50"""
    ).fetchall()
    reasons = crm.db.execute(
        """SELECT reason, COUNT(*) AS n FROM calls WHERE reason != '' AND reason != 'no answer'
           GROUP BY reason ORDER BY n DESC LIMIT 8"""
    ).fetchall()

    count = lambda status: sum(1 for lead in leads if lead["status"] == status)
    called = sum(1 for lead in leads if lead["attempts"] > 0)
    converted = count("converted")
    rate = f"{converted / called * 100:.0f}%" if called else "0%"
    cards = [
        ("Leads", len(leads)), ("Called", called), ("Recovered", converted),
        ("Callbacks", count("callback")), ("Handoffs", count("handoff")), ("Recovery rate", rate),
    ]

    esc = lambda v: html.escape(str(v if v is not None else ""))
    card_html = "".join(f"<div class='card'><span>{esc(k)}</span><b>{esc(v)}</b></div>" for k, v in cards)
    call_rows = "".join(
        f"<tr><td>{esc(c['started_at'])}</td><td>{esc(c['name'])}</td><td><i class='{esc(c['outcome'])}'>"
        f"{esc(c['outcome'])}</i></td><td>{esc(c['reason'])}</td><td>{'Yes' if c['needs_human'] else ''}</td>"
        f"<td>{esc(c['summary'])}</td></tr>"
        for c in calls
    ) or "<tr><td colspan='6'>No calls yet</td></tr>"
    reason_rows = "".join(f"<tr><td>{esc(r['reason'])}</td><td>{r['n']}</td></tr>" for r in reasons) \
        or "<tr><td colspan='2'>No data yet</td></tr>"

    page = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Voice Agent Dashboard</title>
<style>
body {{ font-family: Segoe UI, Arial, sans-serif; margin: 32px; color: #1f2933; background: #f5f7fa; }}
h1 {{ margin: 0 0 4px; }} p.sub {{ color: #6b7785; margin: 0 0 24px; }}
.cards {{ display: grid; grid-template-columns: repeat(6, 1fr); gap: 12px; margin-bottom: 28px; }}
.card {{ background: #fff; border-radius: 10px; padding: 16px; box-shadow: 0 1px 3px rgba(0,0,0,.08); }}
.card span {{ display: block; color: #6b7785; font-size: 13px; }} .card b {{ font-size: 26px; }}
table {{ width: 100%; border-collapse: collapse; background: #fff; border-radius: 10px; overflow: hidden;
        box-shadow: 0 1px 3px rgba(0,0,0,.08); margin-bottom: 28px; }}
th, td {{ text-align: left; padding: 10px 12px; border-bottom: 1px solid #eef1f4; font-size: 14px; }}
th {{ background: #eef1f4; }}
i {{ font-style: normal; padding: 2px 8px; border-radius: 10px; background: #e4e7eb; }}
i.will_complete {{ background: #c6f6d5; }} i.callback {{ background: #feebc8; }}
i.not_interested {{ background: #fed7d7; }} i.needs_help {{ background: #e9d8fd; }}
</style></head><body>
<h1>Voice Agent Dashboard</h1>
<p class="sub">Updated {now():%d %b %Y, %H:%M}</p>
<div class="cards">{card_html}</div>
<h2>Why customers stopped</h2>
<table><tr><th>Reason</th><th>Calls</th></tr>{reason_rows}</table>
<h2>Recent calls</h2>
<table><tr><th>Time</th><th>Lead</th><th>Outcome</th><th>Reason</th><th>Human</th><th>Summary</th></tr>{call_rows}</table>
</body></html>"""
    path.write_text(page, encoding="utf-8")
    return path


# ------------------------------------------------------------------ main

def run(any_time):
    crm = LocalCRM(CFG.db_path)
    rules = CallRules(CFG, any_time=any_time)
    due = Scheduler(crm, rules).due_leads()
    if not due:
        print("Nothing to call right now. Try: python voice_agent.py seed, or add --any-time.")
        return

    agent = VoiceAgent(CFG)
    for lead in due:
        result = agent.call(lead)
        status, next_at = rules.next_status(lead, result)
        if not result.answered:
            result.outcome = "no_answer"
        crm.save_call(lead, result, status, next_at)
        print(f"  Result: {result.outcome} -> lead marked '{status}'"
              + (f", next call {stamp(next_at)}" if next_at else ""))
        if status == "handoff":
            print(f"  >> Handoff: {lead['name']} needs a human. {result.summary}")

    print(f"\nDashboard: {build_dashboard(crm, CFG.dashboard_path)}")


def main():
    parser = argparse.ArgumentParser(description="Local voice agent for drop off loan leads")
    parser.add_argument("command", choices=["seed", "run", "dashboard"])
    parser.add_argument("--any-time", action="store_true", help="ignore calling hours")
    args = parser.parse_args()

    if args.command == "seed":
        added = LocalCRM(CFG.db_path).seed()
        print(f"Added {added} demo leads to {CFG.db_path.name}")
    elif args.command == "run":
        run(args.any_time)
    else:
        print(f"Dashboard: {build_dashboard(LocalCRM(CFG.db_path), CFG.dashboard_path)}")


if __name__ == "__main__":
    main()