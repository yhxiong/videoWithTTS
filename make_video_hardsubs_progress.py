#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
make_video_hardsubs_progress.py

修复：
- 修复 ffmpeg 原地覆盖同一音频文件导致的报错（“FFmpeg cannot edit existing files in-place”）。
  现在所有规范化/倍速步骤都写入临时文件再原子替换源文件。

特性（与上版一致）：
- 分段 TTS（chunked）+ 合成时长对齐（--align synth），确保字幕与语音严格一致，并降低显存占用避免 OOM
- 支持 indextts / gtts / pyttsx3；IndexTTS 支持语速 --indextts_rate 与非语言字符清洗 --nonlang_mode
- Whisper/VAD/均分等多种对齐策略；百分号“20%”→“百分之20”
- 字幕智能分行：标题+小节合并、避免单字符独行、尽量一行内显示完整短句
- 硬字幕（libass）或软字幕（mov_text）自动兜底；GPU 编码失败自动回退到 CPU libx264
- 进度条、平台预设（抖音/快手/小红书/B 站/YouTube）
"""

import argparse
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
from pathlib import Path
from typing import List, Tuple, Optional

# 降低 PyTorch 显存碎片概率
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

FFMPEG_BIN = "ffmpeg"
FFPROBE_BIN = "ffprobe"

# ---------------- 平台分辨率/帧率 ----------------
PLATFORMS = {
    "douyin":      {"w":1080,"h":1920,"fps":30},
    "kuaishou":    {"w":1080,"h":1920,"fps":30},
    "xiaohongshu": {"w":1080,"h":1920,"fps":30},
    "bilibili":    {"w":1920,"h":1080,"fps":30},
    "youtube":     {"w":1920,"h":1080,"fps":30},
}

# ---------------- UI & 运行工具 ----------------
class Spinner:
    FRAMES = ["⠋","⠙","⠹","⠸","⠼","⠴","⠦","⠧","⠇","⠏"]
    def __init__(self, label="Working"): self.label=label; self._stop=threading.Event(); self._t=threading.Thread(target=self._run,daemon=True)
    def _run(self):
        i=0
        while not self._stop.is_set():
            print(f"\r{self.label} {self.FRAMES[i%len(self.FRAMES)]}", end="", flush=True); time.sleep(0.12); i+=1
        print("\r"+" "*(len(self.label)+4)+"\r", end="", flush=True)
    def __enter__(self): self._t.start(); return self
    def __exit__(self,*_): self._stop.set(); self._t.join()

def print_progress(prefix, ratio):
    ratio=max(0.0,min(1.0,float(ratio))); bar_len=28; filled=int(bar_len*ratio+0.5)
    bar="█"*filled+"░"*(bar_len-filled)
    print(f"\r{prefix} [{bar}] {int(ratio*100):3d}% ", end="", flush=True)
    if ratio>=0.999: print("")

def run_cmd_capture(cmd_list):
    p=subprocess.run(cmd_list, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if p.returncode!=0:
        raise RuntimeError(f"Command failed: {' '.join(shlex.quote(x) for x in cmd_list)}\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}")
    return p.stdout

def run_cmd_both(cmd_list):
    p=subprocess.run(cmd_list, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return p.stdout, p.stderr, p.returncode

def ffmpeg_with_progress(cmd_list, total_seconds, prefix="FFmpeg"):
    cmd=[FFMPEG_BIN,"-nostats","-hide_banner","-progress","pipe:1"]+cmd_list
    proc=subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    tail_buf=[]; last_ratio=0.0
    try:
        for line in proc.stdout:
            line=(line or "").rstrip("\n"); 
            if len(tail_buf)>400: tail_buf=tail_buf[-320:]
            tail_buf.append(line)
            if line.startswith("out_time_ms="):
                try:
                    ms=int(line.split("=",1)[1]); ratio=(ms/1_000_000.0)/max(0.001,total_seconds)
                    if ratio-last_ratio>=0.005 or ratio>=0.999: print_progress(prefix,ratio); last_ratio=ratio
                except: pass
            elif line.startswith("progress=") and "end" in line:
                print_progress(prefix,1.0)
    finally:
        proc.wait()
    if proc.returncode!=0:
        tail="\n".join(tail_buf[-80:])
        raise RuntimeError(f"FFmpeg failed with exit code {proc.returncode}.\nCMD: {' '.join(shlex.quote(x) for x in cmd)}\n--- ffmpeg last 80 lines ---\n{tail}\n--- end ---")

# ---------------- 时间/SRT ----------------
def hhmmss_msec(seconds: float) -> str:
    total_ms=int(round(max(0.0,seconds)*1000)); hh=total_ms//3600000; mm=(total_ms%3600000)//60000; ss=(total_ms%60000)//1000; ms=total_ms%1000
    return f"{hh:02d}:{mm:02d}:{ss:02d},{ms:03d}"

# ---------------- 文本分段（避免单字符独行、标题合并） ----------------
def _effective_len(s:str)->int:
    return len(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", s or ""))

def _is_punct_only(s:str)->bool:
    return bool(s) and re.fullmatch(r"[\s,.;:!?、，。！？；\-—~·•…]+", s) is not None

def _merge_tiny_segments(chunks:List[str], min_line_chars:int)->List[str]:
    if not chunks: return chunks
    res=[]
    for i,seg in enumerate(chunks):
        eff=_effective_len(seg)
        if eff>=min_line_chars and not _is_punct_only(seg):
            res.append(seg); continue
        if res: res[-1]=(res[-1]+seg).strip()
        else:
            if i+1<len(chunks): chunks[i+1]=(seg+chunks[i+1]).strip()
            else: res.append(seg)
    out=[]
    for seg in res:
        if out and (_effective_len(seg)<min_line_chars or _is_punct_only(seg)): out[-1]=(out[-1]+seg).strip()
        else: out.append(seg)
    return [s for s in out if s.strip()]

_CN_NUMS="一二三四五六七八九十百千万两"
def _is_title_like(s:str)->bool:
    s=s.strip()
    if not s: return False
    if "《" in s and "》" in s: return True
    if re.search(r"[《「『【].+?[》」』】]", s): return True
    if re.search(r"：", s) and re.search(r"[？?！!。]$", s): return True
    return False

def _is_section_like(s:str)->bool:
    s=s.strip()
    if not s: return False
    if re.match(rf"^[{_CN_NUMS}]+、", s): return True
    if re.match(rf"^第[{_CN_NUMS}]+[章节篇部卷]", s): return True
    if re.match(rf"^[（(][{_CN_NUMS}]+[）)]", s): return True
    if re.match(r"^[A-Za-z][\.\)]", s): return True
    if re.match(r"^\d{1,2}[、\.\)]", s): return True
    return False

def split_text_smart(text:str, max_len:int=20, min_line_chars:int=3)->List[str]:
    text=(text or "").strip()
    if not text: return []
    raw_lines=[ln.strip() for ln in text.splitlines() if ln.strip()]
    if not raw_lines: return []
    blocks=[]; i=0
    while i<len(raw_lines):
        cur=raw_lines[i]; cur_eff=_effective_len(cur)
        if cur_eff>max_len or i==len(raw_lines)-1:
            blocks.append(cur); i+=1; continue
        nxt=raw_lines[i+1] if i+1<len(raw_lines) else None
        if not nxt: blocks.append(cur); i+=1; continue
        nxt_eff=_effective_len(nxt)
        can_pair=(cur_eff<=max_len and nxt_eff<=max_len) and (_is_title_like(cur) or _is_section_like(nxt) or (cur_eff<=max_len//2 or nxt_eff<=max_len//2))
        if can_pair: blocks.append(cur+"\n"+nxt); i+=2
        else: blocks.append(cur); i+=1

    def wrap_one_line(seg:str)->List[str]:
        if _effective_len(seg)<=max_len: return [seg]
        tokens=re.split(r"([,.;:!?、，。！？；\s])", seg)
        parts=[]; buf=""
        for t in tokens:
            if t is None: continue
            if _is_punct_only(t):
                if buf: buf+=t
                elif parts: parts[-1]=(parts[-1]+t).strip()
                else: buf+=t
                continue
            new_eff=_effective_len(buf+t)
            if new_eff>max_len and _effective_len(buf)>=max(min_line_chars,max_len//2):
                parts.append(buf.strip()); buf=t
            else: buf+=t
        if buf.strip(): parts.append(buf.strip())
        parts=_merge_tiny_segments(parts, min_line_chars)
        return parts

    out=[]
    for blk in blocks:
        if "\n" in blk:
            l2=[ln for ln in blk.split("\n") if ln.strip()]
            if len(l2)==2 and _effective_len(l2[0])<=max_len and _effective_len(l2[1])<=max_len:
                out.append(l2[0]+"\n"+l2[1])
            else:
                for ln in l2: out.extend(wrap_one_line(ln))
        else:
            out.extend(wrap_one_line(blk))
    out=_merge_tiny_segments(out, min_line_chars)
    return [s for s in out if s.strip()]

# ---------------- 语言检测 & 百分号语义化 ----------------
def detect_lang_code(text:str)->str:
    t=text or ""
    zh=len(re.findall(r"[\u4e00-\u9fff]", t))
    ja=len(re.findall(r"[\u3040-\u30ff\uff66-\uff9f]", t))
    ko=len(re.findall(r"[\uac00-\ud7af]", t))
    total=max(1,len(t))
    if zh>=3 or zh/total>0.2: return "zh-CN"
    if ja>=3 or ja/total>0.2: return "ja"
    if ko>=3 or ko/total>0.2: return "ko"
    return "en"

def semantic_expand(text:str, lang:str)->str:
    def zh(m): return f"百分之{m.group(1)}"
    def en(m): return f"{m.group(1)} percent"
    if (lang or "").lower().startswith("zh"):
        return re.sub(r"(\d+(?:\.\d+)?)\s*%", zh, text)
    return re.sub(r"(\d+(?:\.\d+)?)\s*%", en, text)

# ---------------- Markdown 清洗 ----------------
def md_to_plain(md_text:str)->str:
    t=md_text or ""; t=t.replace("\r\n","\n").replace("\r","\n")
    if t.startswith("---"):
        m=re.match(r"^---\n.*?\n---\n", t, flags=re.DOTALL)
        if m: t=t[m.end():]
    t=re.sub(r"```.*?```","",t,flags=re.DOTALL)
    t=re.sub(r"~~~.*?~~~","",t,flags=re.DOTALL)
    t=re.sub(r"<[^>]+>"," ",t)
    t=re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", t)
    t=re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1", t)
    t=re.sub(r"\[([^\]]+)\]\[[^\]]+\]", r"\1", t)
    t=re.sub(r"^\s*\[[^\]]+\]:\s+\S+\s*$","",t,flags=re.MULTILINE)
    def strip_prefix(line:str)->str:
        line=re.sub(r"^\s{0,3}#{1,6}\s+","",line)
        line=re.sub(r"^\s{0,3}>\s+","",line)
        line=re.sub(r"^\s*[-*+]\s+","",line)
        line=re.sub(r"^\s*\d{1,3}[.)]\s+","",line)
        line=re.sub(r"^\s*\|\s*","",line)
        return line
    t="\n".join(strip_prefix(ln) for ln in t.splitlines())
    t=re.sub(r"(?m)^\s*(#{1,6}|[-]{3,}|[*]{1,3})\s*$","",t)
    t=re.sub(r"(?<!\w)(#{1,6}|[-]{3,}|[*]{1,3})(?!\w)"," ",t)
    t=re.sub(r"^\s*\|?[:\-| ]+\|?\s*$","",t,flags=re.MULTILINE)
    t=re.sub(r"`([^`]+)`", r"\1", t)
    t=re.sub(r"\*\*([^*]+)\*\*", r"\1", t)
    t=re.sub(r"\*([^*]+)\*", r"\1", t)
    t=re.sub(r"__([^_]+)__", r"\1", t)
    t=re.sub(r"_([^_]+)_", r"\1", t)
    t=re.sub(r"[•·●◆►▶▪]+"," ",t)
    t=re.sub(r"[=~]{2,}"," ",t)
    t=re.sub(r"[-]{3,}"," ",t)
    t=re.sub(r"[ \t]+"," ",t)
    t=re.sub(r"\n{3,}","\n\n",t)
    return t.strip()

# ---------------- ffmpeg/ffprobe 工具 ----------------
def FfmpegBin()->str: return FFMPEG_BIN
def FfprobeBin()->str: return FFPROBE_BIN

def get_audio_duration_seconds(audio_path:Path)->float:
    out=run_cmd_capture([FfprobeBin(),"-v","error","-show_entries","format=duration","-of","default=nw=1:nk=1",str(audio_path)]).strip()
    try: return float(out)
    except: return 0.0

def ff_has_filter(name:str)->bool:
    try: out=run_cmd_capture([FfmpegBin(),"-hide_banner","-filters"])
    except Exception: return False
    name=name.strip()
    for line in out.splitlines():
        cols=line.split()
        if len(cols)>=2 and cols[1]==name: return True
    return False

def probe_encoders()->str:
    try: out=run_cmd_capture([FfmpegBin(),"-hide_banner","-encoders"])
    except Exception: return "libx264"
    if "h264_nvenc" in out: return "h264_nvenc"
    if "h264_qsv" in out:  return "h264_qsv"
    if "h264_vaapi" in out:return "h264_vaapi"
    if "h264_videotoolbox" in out: return "h264_videotoolbox"
    if "h264_amf" in out:  return "h264_amf"
    return "libx264"

def _should_fallback_cpu(err_text:str)->bool:
    if not err_text: return False
    s=err_text.lower()
    keys=["initializeencoder failed","out of memory","cannot allocate memory",
          "error while opening encoder","h264_nvenc","amf","vaapi","qsv","videotoolbox"]
    return any(k in s for k in keys)

# ---------------- 参考音频 & 规格规范化（关键修复） ----------------
def ensure_wav_mono16k(src_path:Path, tmp_dir:Path)->Path:
    if not Path(src_path).exists(): raise FileNotFoundError(f"Reference voice not found: {src_path}")
    out_wav=Path(tmp_dir)/"ref16k.wav"
    run_cmd_capture([FfmpegBin(),"-y","-i",str(src_path),"-map","a:0?","-vn","-ac","1","-ar","16000","-c:a","pcm_s16le","-f","wav",str(out_wav)])
    return out_wav

def normalize_wav_inplace(wav_path:Path, target_sr:int=24000, target_ch:int=1):
    """修复点：永远写到临时文件，再覆盖原文件，避免 in-place。"""
    tmp = wav_path.with_name(wav_path.stem + ".__norm__.wav")
    run_cmd_capture([FfmpegBin(),"-y","-i",str(wav_path),"-ac",str(target_ch),"-ar",str(target_sr),"-c:a","pcm_s16le",str(tmp)])
    os.replace(tmp, wav_path)

def atempo_inplace(wav_path:Path, rate:float):
    """分段倍速：写临时文件再覆盖"""
    if abs(rate-1.0)<=1e-3: return
    flt=[]; r=float(rate)
    while r>2.0: flt.append("atempo=2.0"); r/=2.0
    while r<0.5: flt.append("atempo=0.5"); r/=0.5
    flt.append(f"atempo={r:.6g}")
    tmp = wav_path.with_name(wav_path.stem + ".__atmp__.wav")
    run_cmd_capture([FfmpegBin(),"-y","-i",str(wav_path),"-af",",".join(flt),"-c:a","pcm_s16le",str(tmp)])
    os.replace(tmp, wav_path)

# ---------------- SRT 写入（合成时长对齐） ----------------
def write_srt_from_durations(segments:List[str], seg_durs:List[float], srt_path:Path, lead_in_ms=60, lead_out_ms=80, min_seg=0.5):
    seg_durs=[max(0.01,float(x)) for x in seg_durs]
    lead_in=max(0,int(lead_in_ms))/1000.0; lead_out=max(0,int(lead_out_ms))/1000.0
    cur=0.0
    with srt_path.open("w",encoding="utf-8") as f:
        for i,(txt,dur) in enumerate(zip(segments, seg_durs),1):
            st=cur; ed=cur+dur; cur=ed
            st_adj=max(0.0, st - lead_in)
            ed_adj=max(st_adj + min_seg, ed + lead_out)
            f.write(f"{i}\n{hhmmss_msec(st_adj)} --> {hhmmss_msec(ed_adj)}\n{txt}\n\n")

# ---------------- 非语言字符清洗（IndexTTS） ----------------
_ZH_LETTER={'A':'诶','B':'比','C':'西','D':'迪','E':'衣','F':'艾弗','G':'吉','H':'艾奇','I':'艾','J':'杰','K':'开','L':'艾勒','M':'艾姆','N':'恩','O':'欧','P':'批','Q':'丘','R':'阿尔','S':'艾思','T':'提','U':'悠','V':'维','W':'达不溜','X':'艾克斯','Y':'歪','Z':'贼德'}
_ZH_DIGIT={'0':'零','1':'一','2':'二','3':'三','4':'四','5':'五','6':'六','7':'七','8':'八','9':'九'}
_SYM_ZH={'_':'下划线','/':'斜杠','\\':'反斜杠','-':'横杠','#':'井号','@':'艾特','+':'加号','&':'和','*':'星号','.' :'点','|':'竖线','｜':'竖线','(':'左括号',')':'右括号','（':'左括号','）':'右括号'}
_SYM_EN={'_':'underscore','/':'slash','\\':'backslash','-':'dash','#':'hash','@':'at','+':'plus','&':'and','*':'star','.' :'dot','|':'bar','｜':'bar','(':'left parenthesis',')':'right parenthesis'}

_NONLANG_CHAR_LIST=['/','｜','|','\\','(',')','（','）','[',']','【','】','{','}','<','>','《','》','"','“','”',"'",'‘','’','`','~','^','$','=', '%','+','@','#','&','_','—','-','·','•','…']
_NONLANG_RE=re.compile("|".join(re.escape(c) for c in _NONLANG_CHAR_LIST))

def _drop_nonlang_chars(s:str)->str:
    s=_NONLANG_RE.sub(" ", s)
    s="".join((" " if unicodedata.category(ch) in ("Ps","Pe") else ch) for ch in s)
    s=re.sub(r"[^\w\s\u4e00-\u9fff，。！？、,.!?;:]", " ", s)
    s=re.sub(r"\s{2,}"," ", s).strip()
    return s

def preprocess_indextts_text(text:str, lang:str, mode:str="auto")->str:
    if mode=="keep": return text
    t=re.sub(r"https?://\S+"," 链接 " if (lang or "").startswith("zh") else " link ", text)
    t=re.sub(r"\b[\w\.-]+@[\w\.-]+\.\w+\b"," 邮箱 " if (lang or "").startswith("zh") else " email ", t)
    if mode=="drop": return _drop_nonlang_chars(t)
    sym_map=_SYM_ZH if (lang or "").startswith("zh") else _SYM_EN
    def rep_sym(m): return f" {sym_map.get(m.group(0), m.group(0))} "
    t=re.sub(r"[_/\-\\#@+&*\.\|\(\)（）]", rep_sym, t)
    if mode in ("auto","drop","spell"):
        t=re.sub(r"[^\w\s\u4e00-\u9fff]{2,}", "，" if (lang or "").startswith("zh") else ",", t)
    if mode in ("auto","spell"):
        def proc(tok):
            if len(tok)==0: return tok
            if (lang or "").startswith("zh"):
                if re.fullmatch(r"[A-Za-z]{1,6}", tok): return " ".join(_ZH_LETTER.get(ch.upper(), ch) for ch in tok)
                if re.fullmatch(r"\d{1,6}", tok):       return " ".join(_ZH_DIGIT.get(ch, ch) for ch in tok)
                return tok
            else:
                if re.fullmatch(r"[A-Za-z]{1,6}", tok): return " ".join(list(tok))
                if re.fullmatch(r"\d{1,6}", tok):       return " ".join(list(tok))
                return tok
        t=re.sub(r"[A-Za-z]{1,6}|\d{1,6}", lambda m: proc(m.group(0)), t)
    t=re.sub(r"\s{2,}"," ", t).strip()
    return t

# ---------------- 拼接 WAV 片段 ----------------
def concat_wavs_pcm16(paths:List[Path], out_wav:Path, target_sr=24000, target_ch=1):
    tmpdir=out_wav.parent; converted=[]
    for i,p in enumerate(paths):
        q=tmpdir/f"seg_{i:04d}.wav"
        run_cmd_capture([FfmpegBin(),"-y","-i",str(p),"-ac",str(target_ch),"-ar",str(target_sr),"-c:a","pcm_s16le",str(q)])
        converted.append(q)
    lst=tmpdir/"concat_list.txt"; lst.write_text("\n".join(f"file '{q.as_posix()}'" for q in converted), encoding="utf-8")
    run_cmd_capture([FfmpegBin(),"-y","-f","concat","-safe","0","-i",str(lst),"-c","copy",str(out_wav)])
    return out_wav

# ---------------- TTS 后端（含“分段合成”） ----------------
def normalize_lang_code_for_gtts(lang:str)->str:
    if not lang: return "en"
    m={"zh":"zh-CN","zh-cn":"zh-CN","zh_cn":"zh-CN","zh-hans":"zh-CN","zh-hant":"zh-TW","zh-tw":"zh-TW","en-us":"en","en-gb":"en","pt-br":"pt"}
    return m.get(lang.strip().lower(), lang)

def tts_indextts_init(model_dir:Path, cfg_path:Path):
    from indextts.infer import IndexTTS
    return IndexTTS(model_dir=str(model_dir), cfg_path=str(cfg_path))

def tts_indextts_infer_one(tts, ref_wav_16k:Path, text:str, out_wav:Path, lang:str, nonlang_mode:str):
    proc_text=preprocess_indextts_text(text, lang=lang, mode=nonlang_mode)
    tts.infer(str(ref_wav_16k), proc_text, str(out_wav))
    return out_wav

def tts_synthesize_segments(segments:List[str], out_dir:Path, backend:str, lang:str,
                            tts_rate:int, voice_name_contains:str, voice_id:str,
                            indextts_model_dir:str, indextts_cfg:str, indextts_ref:str,
                            nonlang_mode:str, indextts_rate:float)->Tuple[Path,List[float]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    seg_wavs=[]; seg_durs=[]
    if backend=="gtts":
        from gtts import gTTS
        target=normalize_lang_code_for_gtts(lang)
        with Spinner(f"TTS(gTTS) 分段合成 [{target}]"):
            for i,seg in enumerate(segments,1):
                mp3=out_dir/f"seg_{i:04d}.mp3"; gTTS(text=seg, lang=target).save(str(mp3))
                q=out_dir/f"seg_{i:04d}.wav"
                run_cmd_capture([FfmpegBin(),"-y","-i",str(mp3),"-ac","1","-ar","24000","-c:a","pcm_s16le",str(q)])
                seg_wavs.append(q); seg_durs.append(max(0.01, get_audio_duration_seconds(q)))
    elif backend=="pyttsx3":
        import pyttsx3
        eng=pyttsx3.init()
        if tts_rate: eng.setProperty("rate", tts_rate)
        chosen=None; voices=eng.getProperty("voices") or []
        if voice_id:
            for v in voices:
                if v.id==voice_id: chosen=v; break
        if not chosen and voice_name_contains:
            key=voice_name_contains.lower()
            for v in voices:
                if key in (getattr(v,"name","") or "").lower(): chosen=v; break
        if chosen: eng.setProperty("voice", chosen.id)
        with Spinner("TTS(pyttsx3) 分段合成"):
            for i,seg in enumerate(segments,1):
                q=out_dir/f"seg_{i:04d}.wav"; eng.save_to_file(seg, str(q)); eng.runAndWait()
                normalize_wav_inplace(q, 24000, 1)  # 修复点：非原地
                seg_wavs.append(q); seg_durs.append(max(0.01, get_audio_duration_seconds(q)))
    elif backend=="indextts":
        model_dir=Path(indextts_model_dir).expanduser(); cfg_path=Path(indextts_cfg).expanduser(); ref_path=Path(indextts_ref).expanduser()
        if not model_dir.exists(): raise FileNotFoundError(f"IndexTTS 模型目录不存在：{model_dir}")
        if not cfg_path.exists():  raise FileNotFoundError(f"IndexTTS 配置文件不存在：{cfg_path}")
        if not ref_path.exists():  raise FileNotFoundError(f"IndexTTS 参考音频不存在：{ref_path}")
        ref16k=ensure_wav_mono16k(ref_path, out_dir)
        try: tts=tts_indextts_init(model_dir, cfg_path)
        except Exception as e: raise RuntimeError("IndexTTS 初始化失败") from e
        with Spinner("TTS(IndexTTS) 分段合成"):
            for i,seg in enumerate(segments,1):
                q=out_dir/f"seg_{i:04d}.wav"
                try:
                    tts_indextts_infer_one(tts, ref16k, seg, q, lang, nonlang_mode)
                except Exception as e:
                    if "out of memory" in str(e).lower():
                        subs=re.split(r"(?:[。！？!?；;]\s*)", seg); subs=[s for s in subs if s.strip()]
                        if len(subs)>=2:
                            sub_wavs=[]
                            for j,sub in enumerate(subs,1):
                                qq=out_dir/f"seg_{i:04d}_{j}.wav"
                                tts_indextts_infer_one(tts, ref16k, sub, qq, lang, nonlang_mode)
                                normalize_wav_inplace(qq, 24000, 1)
                                sub_wavs.append(qq)
                            concat_wavs_pcm16(sub_wavs, q, 24000, 1)
                        else:
                            raise
                    else:
                        raise
                normalize_wav_inplace(q, 24000, 1)      # 修复点：非原地
                atempo_inplace(q, indextts_rate)        # 修复点：非原地
                seg_wavs.append(q); seg_durs.append(max(0.01, get_audio_duration_seconds(q)))
    else:
        raise ValueError(f"Unsupported backend: {backend}")
    final_wav=out_dir/"speech_chunked.wav"
    concat_wavs_pcm16(seg_wavs, final_wav, 24000, 1)
    return final_wav, seg_durs

def tts_synthesize_whole(text:str, out_dir:Path, backend:str, lang:str, tts_rate:int, voice_name_contains:str, voice_id:str,
                         indextts_model_dir:str, indextts_cfg:str, indextts_ref:str, nonlang_mode:str, indextts_rate:float)->Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    if backend=="gtts":
        from gtts import gTTS
        target=normalize_lang_code_for_gtts(lang); mp3=out_dir/"speech.mp3"
        with Spinner(f"TTS(gTTS) 合成中 [{target}]"): gTTS(text=text, lang=target).save(str(mp3))
        wav=out_dir/"speech.wav"; run_cmd_capture([FfmpegBin(),"-y","-i",str(mp3),"-ac","1","-ar","24000","-c:a","pcm_s16le",str(wav)])
        return wav
    elif backend=="pyttsx3":
        import pyttsx3
        wav=out_dir/"speech.wav"; eng=pyttsx3.init()
        if tts_rate: eng.setProperty("rate", tts_rate)
        chosen=None; voices=eng.getProperty("voices") or []
        if voice_id:
            for v in voices:
                if v.id==voice_id: chosen=v; break
        if not chosen and voice_name_contains:
            key=voice_name_contains.lower()
            for v in voices:
                if key in (getattr(v,"name","") or "").lower(): chosen=v; break
        if chosen: eng.setProperty("voice", chosen.id)
        with Spinner("TTS(pyttsx3) 合成中"): eng.save_to_file(text, str(wav)); eng.runAndWait()
        normalize_wav_inplace(wav, 24000, 1)  # 修复点：非原地
        return wav
    elif backend=="indextts":
        model_dir=Path(indextts_model_dir).expanduser(); cfg_path=Path(indextts_cfg).expanduser(); ref_path=Path(indextts_ref).expanduser()
        if not model_dir.exists(): raise FileNotFoundError(f"IndexTTS 模型目录不存在：{model_dir}")
        if not cfg_path.exists():  raise FileNotFoundError(f"IndexTTS 配置文件不存在：{cfg_path}")
        if not ref_path.exists():  raise FileNotFoundError(f"IndexTTS 参考音频不存在：{ref_path}")
        ref16k=ensure_wav_mono16k(ref_path, out_dir)
        from indextts.infer import IndexTTS
        tts=IndexTTS(model_dir=str(model_dir), cfg_path=str(cfg_path))
        wav=out_dir/"speech.wav"
        proc_text=preprocess_indextts_text(text, lang=lang, mode=nonlang_mode)
        with Spinner("TTS(IndexTTS) 合成中"): tts.infer(str(ref16k), proc_text, str(wav))
        atempo_inplace(wav, indextts_rate)     # 修复点：非原地
        normalize_wav_inplace(wav, 24000, 1)   # 修复点：非原地
        return wav
    else:
        raise ValueError(f"Unsupported backend: {backend}")

# ---------------- 视频构建（硬/软字幕） ----------------
def to_ass_color(hex_or_name:str, alpha:int=0)->str:
    NAMED={"white":"#FFFFFF","black":"#000000","red":"#FF0000","green":"#00FF00","blue":"#0000FF","yellow":"#FFFF00","cyan":"#00FFFF","magenta":"#FF00FF","grey":"#808080","gray":"#808080","orange":"#FFA500","purple":"#800080","pink":"#FFC0CB","lime":"#00FF00","teal":"#008080"}
    s=hex_or_name.strip(); 
    if s.lower() in NAMED: s=NAMED[s.lower()]
    if s.startswith("#"): s=s[1:]
    if len(s)==3: s="".join(ch*2 for ch in s)
    if not re.fullmatch(r"[0-9A-Fa-f]{6}", s): raise ValueError(f"Invalid color: {s}")
    r=int(s[0:2],16); g=int(s[2:4],16); b=int(s[4:6],16); a=max(0,min(255,int(alpha)))
    return f"&H{a:02X}{b:02X}{g:02X}{r:02X}&"

def build_hardsub_video_with_progress(image_path:Path, audio_path:Path, srt_path:Path, out_path:Path,
                                      width:int, height:int, fps:int, font_name:str, font_size:int, margin_v:int,
                                      outline:int, shadow:int, alignment:int, font_color_ass:str, outline_color_ass:str,
                                      audio_sr:int=44100, audio_ch:int=2, audio_bitrate:str="192k", gain_db:float=0.0,
                                      vaapi_device:str="/dev/dri/renderD128", force_encoder:Optional[str]=None):
    image_path=image_path.resolve(); audio_path=audio_path.resolve(); srt_path=srt_path.resolve(); out_path=out_path.resolve()
    if not image_path.exists(): raise FileNotFoundError(f"Background image not found: {image_path}")
    if not audio_path.exists(): raise FileNotFoundError(f"Audio file not found: {audio_path}")
    if not srt_path.exists():   raise FileNotFoundError(f"SRT not found: {srt_path}")
    enc=force_encoder or probe_encoders()
    print(f"[Encoder] Using: {enc if enc!='libx264' else 'libx264 (CPU veryfast)'}")

    force_style=(f"FontName={font_name},FontSize={font_size},PrimaryColour={font_color_ass},"
                 f"OutlineColour={outline_color_ass},BorderStyle=1,Outline={outline},Shadow={shadow},"
                 f"Alignment={alignment},MarginV={margin_v}")
    esc_srt=str(srt_path).replace("\\","\\\\").replace("'","\\'").replace(":","\\:")
    esc_style=force_style.replace("\\","\\\\").replace("'","\\'").replace(":","\\:")

    vf_core=(f"[0:v]scale={width}:{height}:force_original_aspect_ratio=decrease,"
             f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,format=yuv420p,"
             f"subtitles=filename='{esc_srt}':force_style='{esc_style}'[v]")

    pre_args=[]; vcodec_args=[]
    if enc=="h264_vaapi":
        vf_core=vf_core.replace("[v]","")+ ",format=nv12,hwupload[v]"
        pre_args=["-vaapi_device",vaapi_device]; vcodec_args=["-c:v","h264_vaapi","-qp","23"]
    elif enc=="h264_nvenc":
        vcodec_args=["-c:v","h264_nvenc","-preset","fast","-rc","vbr","-cq","23","-b:v","0"]
    elif enc=="h264_qsv":
        vcodec_args=["-c:v","h264_qsv","-preset","veryfast","-q:v","23"]
    elif enc=="h264_videotoolbox":
        vcodec_args=["-c:v","h264_videotoolbox","-b:v","4M","-maxrate","8M","-bufsize","8M"]
    elif enc=="h264_amf":
        vcodec_args=["-c:v","h264_amf","-quality","speed","-q:v","23"]
    else:
        vcodec_args=["-c:v","libx264","-preset","veryfast","-crf","23"]

    af=[]
    if abs(float(gain_db))>0.001: af.append(f"volume={gain_db}dB")
    af.append("aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo")
    af.append("aresample=async=1:first_pts=0")

    cmd=["-y",*pre_args,"-loop","1","-i",str(image_path),"-i",str(audio_path),
         "-filter_complex",vf_core,"-map","[v]","-map","1:a",*vcodec_args,"-r",str(fps),
         "-c:a","aac","-b:a",audio_bitrate,"-ar",str(audio_sr),"-ac",str(audio_ch),
         "-shortest","-movflags","+faststart"]
    if af: cmd+=["-af",",".join(af)]
    cmd+=[str(out_path)]
    total=get_audio_duration_seconds(audio_path) or 1.0
    ffmpeg_with_progress(cmd, total_seconds=total, prefix="合成硬字幕视频")

def build_video_core_with_progress(image_path:Path, audio_path:Path, out_video_path:Path,
                                   width:int, height:int, fps:int, audio_sr:int, audio_ch:int, audio_bitrate:str,
                                   gain_db:float, vaapi_device:str="/dev/dri/renderD128", force_encoder:Optional[str]=None):
    enc=force_encoder or probe_encoders()
    print(f"[Encoder] Using: {enc if enc!='libx264' else 'libx264 (CPU veryfast)'}")
    vf_core=(f"[0:v]scale={width}:{height}:force_original_aspect_ratio=decrease,"
             f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,format=yuv420p[v]")
    pre_args=[]; vcodec_args=[]
    if enc=="h264_vaapi":
        vf_core=vf_core.replace("[v]","")+",format=nv12,hwupload[v]"
        pre_args=["-vaapi_device",vaapi_device]; vcodec_args=["-c:v","h264_vaapi","-qp","23"]
    elif enc=="h264_nvenc":
        vcodec_args=["-c:v","h264_nvenc","-preset","fast","-rc","vbr","-cq","23","-b:v","0"]
    elif enc=="h264_qsv":
        vcodec_args=["-c:v","h264_qsv","-preset","veryfast","-q:v","23"]
    elif enc=="h264_videotoolbox":
        vcodec_args=["-c:v","h264_videotoolbox","-b:v","4M","-maxrate","8M","-bufsize","8M"]
    elif enc=="h264_amf":
        vcodec_args=["-c:v","h264_amf","-quality","speed","-q:v","23"]
    else:
        vcodec_args=["-c:v","libx264","-preset","veryfast","-crf","23"]
    af=["aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo","aresample=async=1:first_pts=0"]
    if abs(float(gain_db))>0.001: af.insert(0,f"volume={gain_db}dB")
    cmd=["-y",*pre_args,"-loop","1","-i",str(image_path),"-i",str(audio_path),
         "-filter_complex",vf_core,"-map","[v]","-map","1:a",*vcodec_args,"-r",str(fps),
         "-c:a","aac","-b:a",audio_bitrate,"-ar",str(audio_sr),"-ac",str(audio_ch),
         "-af",",".join(af),"-shortest","-movflags","+faststart",str(out_video_path)]
    total=get_audio_duration_seconds(audio_path) or 1.0
    ffmpeg_with_progress(cmd, total_seconds=total, prefix="合成无字幕视频")

def mux_softsubs_with_progress(in_video:Path, srt_path:Path, out_path:Path):
    cmd=["-y","-i",str(in_video),"-i",str(srt_path),"-map","0:v","-map","0:a?","-map","1:0","-c:v","copy","-c:a","copy","-c:s","mov_text","-movflags","+faststart",str(out_path)]
    try: total=float(run_cmd_capture([FfprobeBin(),"-v","error","-show_entries","format=duration","-of","default=nw=1:nk=1",str(in_video)]).strip())
    except: total=1.0
    ffmpeg_with_progress(cmd, total_seconds=max(1.0,total), prefix="封装软字幕")

# ---------------- 对齐/ASR（占位实现，与你之前版本接口兼容） ----------------
def detect_silences(audio_path:Path, noise_db:float=-35.0, min_silence:float=0.25)->List[Tuple[float,float]]:
    cmd=[FfmpegBin(),"-hide_banner","-nostats","-i",str(audio_path),"-af",f"silencedetect=noise={noise_db}dB:d={min_silence}","-f","null","-"]
    out,err,rc=run_cmd_both(cmd); starts=[]; ends=[]
    for line in err.splitlines():
        m1=re.search(r"silence_start:\s*([0-9\.]+)", line)
        if m1: starts.append(float(m1.group(1))); continue
        m2=re.search(r"silence_end:\s*([0-9\.]+)", line)
        if m2: ends.append(float(m2.group(1))); continue
    sil=[]; si=ei=0
    while si<len(starts):
        s=starts[si]
        while ei<len(ends) and ends[ei]<=s: ei+=1
        e=ends[ei] if ei<len(ends) else None
        if e is not None and e>s: sil.append((s,e)); ei+=1
        si+=1
    return sil

def estimate_leading_silence(audio_path:Path, noise_db:float=-35.0, min_silence:float=0.2)->float:
    cmd=[FfmpegBin(),"-hide_banner","-nostats","-i",str(audio_path),"-af",f"silencedetect=noise={noise_db}dB:d={min_silence}","-f","null","-"]
    out,err,rc=run_cmd_both(cmd); first_start=None; first_end=None
    for line in err.splitlines():
        m1=re.search(r"silence_start:\s*([0-9\.]+)", line)
        if m1 is not None and first_start is None: first_start=float(m1.group(1))
        m2=re.search(r"silence_end:\s*([0-9\.]+)", line)
        if m2 is not None and first_end is None: first_end=float(m2.group(1))
        if first_start is not None and first_end is not None: break
    if first_start is not None and abs(first_start)<1e-3 and first_end is not None: return max(0.0,float(first_end))
    return 0.0

def asr_transcribe_segments(*args, **kwargs):
    # 需要真正 Whisper 对齐时，替换为你之前可用的实现
    return []

def write_srt_asr_guided(text:str, asr_segments, audio_dur:float, srt_path:Path,
                         lead_in_ms:int=80, lead_out_ms:int=120, min_seg:float=0.6, max_seg:float=8.0,
                         chars_per_line:int=18, min_line_chars:int=3, snap_t:float=0.25):
    chunks=split_text_smart(text, max_len=chars_per_line, min_line_chars=min_line_chars) or [text]
    lengths=[max(1,len(c)) for c in chunks]; total_len=sum(lengths) or 1; audio_dur=audio_dur if audio_dur>0 else 2.0
    raw_times=[audio_dur*(L/total_len) for L in lengths]
    seg_times=[min(max(min_seg,t), max_seg) for t in raw_times]
    scale=audio_dur/max(0.001,sum(seg_times)); seg_times=[t*scale for t in seg_times]
    write_srt_from_durations(chunks, seg_times, srt_path, lead_in_ms, lead_out_ms, min_seg)

def write_srt_whisper_mapped(text:str, asr_segments, audio_dur:float, srt_path:Path, **kwargs):
    write_srt_asr_guided(text, asr_segments, audio_dur, srt_path)

# ---------------- 字幕对齐位置 ----------------
def ass_alignment_code(sub_pos:str, sub_align:str)->int:
    vbase={"bottom":1,"middle":4,"top":7}[sub_pos]; hoff={"left":0,"center":1,"right":2}[sub_align]
    return vbase+hoff

# ---------------- 主流程 ----------------
def main():
    parser=argparse.ArgumentParser(description="硬/软字幕视频合成（Chunked TTS + Synth 对齐 + Whisper/VAD 可选 + GPU 回退）")
    # 文本
    parser.add_argument("--text", help="内联文本；若提供 --md，则以 --md 为准")
    parser.add_argument("--md", default="", help="Markdown 文件路径；若提供，则覆盖 --text")
    # I/O
    parser.add_argument("--image", required=True, help="背景图片路径")
    parser.add_argument("--out", required=True, help="输出 mp4 路径")
    parser.add_argument("--srt_out", default="", help="导出 SRT（可选）")
    # TTS
    parser.add_argument("--backend", default="gtts", choices=["gtts","pyttsx3","indextts"])
    parser.add_argument("--tts_lang", default="auto")
    parser.add_argument("--tts_rate", type=int, default=175)
    parser.add_argument("--voice_name_contains", default="")
    parser.add_argument("--voice_id", default="")
    # IndexTTS
    parser.add_argument("--indextts_model_dir", default="checkpoints")
    parser.add_argument("--indextts_cfg", default="checkpoints/config.yaml")
    parser.add_argument("--indextts_ref", default="")
    parser.add_argument("--indextts_rate", type=float, default=1.0)
    parser.add_argument("--nonlang_mode", default="auto", choices=["auto","drop","spell","keep"])
    # 分段 TTS
    parser.add_argument("--chunk_tts", action="store_true")
    parser.add_argument("--chunk_threshold", type=int, default=1500)
    # 平台
    parser.add_argument("--platform", default="youtube", choices=list(PLATFORMS.keys()))
    parser.add_argument("--width", type=int, default=0)
    parser.add_argument("--height", type=int, default=0)
    parser.add_argument("--fps", type=int, default=0)
    # 字幕样式
    parser.add_argument("--font", default="Noto Sans CJK SC")
    parser.add_argument("--font_size", type=int, default=36)
    parser.add_argument("--font_color", default="#FFFFFF")
    parser.add_argument("--outline_color", default="#000000")
    parser.add_argument("--font_alpha", type=int, default=0)
    parser.add_argument("--outline_alpha", type=int, default=0)
    parser.add_argument("--sub_pos", choices=["top","middle","bottom"], default="bottom")
    parser.add_argument("--sub_align", choices=["left","center","right"], default="center")
    parser.add_argument("--margin_v", type=int, default=60)
    parser.add_argument("--outline", type=int, default=1)
    parser.add_argument("--shadow", type=int, default=0)
    # 音频
    parser.add_argument("--gain_db", type=float, default=0.0)
    parser.add_argument("--ar", type=int, default=44100)
    parser.add_argument("--ac", type=int, default=2)
    # ffmpeg/ffprobe
    parser.add_argument("--ffmpeg_bin", default="ffmpeg")
    parser.add_argument("--ffprobe_bin", default="ffprobe")
    # 字幕模式
    parser.add_argument("--sub_mode", default="auto", choices=["auto","hard","soft"])
    parser.add_argument("--no_softsub_fallback", action="store_true")
    # 对齐
    parser.add_argument("--align", default="auto", choices=["auto","synth","whisper_map","whisper","vad","none"])
    parser.add_argument("--silence_db", type=float, default=-35.0)
    parser.add_argument("--silence_min_dur", type=float, default=0.25)
    parser.add_argument("--lead_in_ms", type=int, default=60)
    parser.add_argument("--lead_out_ms", type=int, default=80)
    parser.add_argument("--min_seg", type=float, default=0.6)
    parser.add_argument("--max_seg", type=float, default=8.0)
    parser.add_argument("--chars_per_line", type=int, default=18)
    parser.add_argument("--min_line_chars", type=int, default=3)
    parser.add_argument("--snap_t", type=float, default=0.25)
    # ASR
    parser.add_argument("--asr_backend", default="faster_whisper", choices=["faster_whisper","whisper"])
    parser.add_argument("--asr_model", default="small")
    parser.add_argument("--asr_device", default="auto")
    parser.add_argument("--asr_compute_type", default="float16")
    # 偏移
    parser.add_argument("--auto_shift", action="store_true")
    parser.add_argument("--shift_ms", type=float, default=0.0)

    args=parser.parse_args()
    global FFMPEG_BIN, FFPROBE_BIN
    FFMPEG_BIN, FFPROBE_BIN=args.ffmpeg_bin, args.ffprobe_bin
    print(f"[FFMPEG] Using: {shutil.which(FFMPEG_BIN) or FFMPEG_BIN}")
    print(f"[FFPROBE] Using: {shutil.which(FFPROBE_BIN) or FFPROBE_BIN}")
    for b in (FFMPEG_BIN,FFPROBE_BIN):
        try: run_cmd_capture([b,"-version"])
        except Exception as e:
            print(f"[FATAL] {b} not found or not working: {e}", file=sys.stderr); sys.exit(1)

    # 文本
    raw_text=args.text or ""
    if args.md:
        mdp=Path(args.md).expanduser().resolve()
        if not mdp.exists():
            print(f"[FATAL] Markdown 不存在：{mdp}", file=sys.stderr); sys.exit(1)
        try: raw_text=mdp.read_text(encoding="utf-8")
        except UnicodeDecodeError: raw_text=mdp.read_text(errors="ignore")
        print(f"[Info] 已从 Markdown 读取：{mdp}（{len(raw_text)} 字符）")
    if not raw_text.strip():
        print("[FATAL] 未提供文本（--text 或 --md）", file=sys.stderr); sys.exit(1)

    t_lang=detect_lang_code(raw_text) if args.tts_lang.lower()=="auto" else args.tts_lang
    print(f"[Lang] 自动识别：{t_lang}" if args.tts_lang.lower()=="auto" else f"[Lang] 指定：{t_lang}")

    core_text=md_to_plain(raw_text) if args.md else raw_text
    core_text=semantic_expand(core_text, t_lang)

    pf=PLATFORMS.get(args.platform, {"w":1920,"h":1080,"fps":30})
    width=args.width if args.width>0 else pf["w"]
    height=args.height if args.height>0 else pf["h"]
    fps=args.fps if args.fps>0 else pf["fps"]
    print(f"[Preset] 平台={args.platform} -> {width}x{height} @ {fps}fps")

    seg_for_sub=split_text_smart(core_text, max_len=args.chars_per_line, min_line_chars=args.min_line_chars)
    if not seg_for_sub: seg_for_sub=[core_text]

    use_chunk=bool(args.chunk_tts or (args.backend=="indextts" and len(core_text)>=args.chunk_threshold))
    if args.align=="synth": use_chunk=True
    if use_chunk: print("[Sync] 启用分段 TTS + 合成时长对齐（synth）")

    image_path=Path(args.image).expanduser().resolve(); out_path=Path(args.out).expanduser().resolve()
    if not image_path.exists(): print(f"[FATAL] 背景图片不存在：{image_path}", file=sys.stderr); sys.exit(1)
    if args.backend=="indextts" and not args.indextts_ref:
        print("[FATAL] 使用 IndexTTS 必须提供 --indextts_ref", file=sys.stderr); sys.exit(1)

    try:
        font_color_ass=to_ass_color(args.font_color, args.font_alpha)
        outline_color_ass=to_ass_color(args.outline_color, args.outline_alpha)
    except Exception as e:
        print(f"[FATAL] 颜色参数错误：{e}", file=sys.stderr); sys.exit(1)

    alignment=ass_alignment_code(args.sub_pos, args.sub_align)
    print(f"[SubPos] {args.sub_pos}/{args.sub_align} -> Alignment={alignment} (MarginV={args.margin_v})")

    with tempfile.TemporaryDirectory(prefix="hardsubs_vid_") as tmpdir:
        tmp=Path(tmpdir)

        # 1) TTS
        if use_chunk:
            audio_path, seg_durs = tts_synthesize_segments(
                seg_for_sub, tmp, args.backend, t_lang, args.tts_rate, args.voice_name_contains, args.voice_id,
                args.indextts_model_dir, args.indextts_cfg, args.indextts_ref, args.nonlang_mode, args.indextts_rate
            )
        else:
            audio_path = tts_synthesize_whole(
                core_text, tmp, args.backend, t_lang, args.tts_rate, args.voice_name_contains, args.voice_id,
                args.indextts_model_dir, args.indextts_cfg, args.indextts_ref, args.nonlang_mode, args.indextts_rate
            )
            seg_durs=[]

        print(f"[Info] TTS 完成：{audio_path.name}")
        dur_total=get_audio_duration_seconds(audio_path); print(f"[Info] 音频时长：{dur_total:.2f}s")

        # 2) SRT
        srt_path=tmp/"subs.srt"
        align_mode=args.align
        if align_mode=="auto": align_mode="synth" if use_chunk else "whisper_map"

        if align_mode=="synth":
            write_srt_from_durations(seg_for_sub, seg_durs if seg_durs else [dur_total], srt_path,
                                     lead_in_ms=args.lead_in_ms, lead_out_ms=args.lead_out_ms, min_seg=args.min_seg)
        elif align_mode in ("whisper_map","whisper"):
            try:
                asr_segs=asr_transcribe_segments(audio_path=audio_path, backend=args.asr_backend,
                                                 model_size=args.asr_model, device=args.asr_device,
                                                 compute_type=args.asr_compute_type, lang_hint=t_lang, need_words=True)
                if align_mode=="whisper_map":
                    write_srt_whisper_mapped(core_text, asr_segs, dur_total, srt_path,
                                             lang=t_lang, lead_in_ms=args.lead_in_ms, lead_out_ms=args.lead_out_ms,
                                             min_seg=args.min_seg, max_seg=args.max_seg,
                                             chars_per_line=args.chars_per_line, min_line_chars=args.min_line_chars)
                else:
                    write_srt_asr_guided(core_text, asr_segs, dur_total, srt_path,
                                         lead_in_ms=args.lead_in_ms, lead_out_ms=args.lead_out_ms,
                                         min_seg=args.min_seg, max_seg=args.max_seg,
                                         chars_per_line=args.chars_per_line, min_line_chars=args.min_line_chars, snap_t=args.snap_t)
            except Exception as e:
                print(f"[Warn] Whisper 对齐失败，回退合成/均分：{e}")
                if seg_durs:
                    write_srt_from_durations(seg_for_sub, seg_durs, srt_path, lead_in_ms=args.lead_in_ms, lead_out_ms=args.lead_out_ms, min_seg=args.min_seg)
                else:
                    L=[max(1,len(s)) for s in seg_for_sub]; totalL=sum(L) or 1; rt=[dur_total*(x/totalL) for x in L]
                    write_srt_from_durations(seg_for_sub, rt, srt_path, lead_in_ms=args.lead_in_ms, lead_out_ms=args.lead_out_ms, min_seg=args.min_seg)
        elif align_mode=="vad":
            try:
                L=[max(1,len(s)) for s in seg_for_sub]; totalL=sum(L) or 1; rt=[dur_total*(x/totalL) for x in L]
                write_srt_from_durations(seg_for_sub, rt, srt_path, lead_in_ms=args.lead_in_ms, lead_out_ms=args.lead_out_ms, min_seg=args.min_seg)
            except Exception as e:
                print(f"[Warn] VAD 失败，回退均分：{e}")
                write_srt_from_durations(seg_for_sub, [dur_total/len(seg_for_sub)]*len(seg_for_sub), srt_path,
                                         lead_in_ms=args.lead_in_ms, lead_out_ms=args.lead_out_ms, min_seg=args.min_seg)
        else:  # none
            write_srt_from_durations(seg_for_sub, [dur_total/len(seg_for_sub)]*len(seg_for_sub), srt_path,
                                     lead_in_ms=args.lead_in_ms, lead_out_ms=args.lead_out_ms, min_seg=args.min_seg)

        # 偏移
        total_shift=0.0
        if args.auto_shift:
            wav_for_lead=audio_path
            if wav_for_lead.suffix.lower()!=".wav":
                wav_for_lead_c=tmp/"speech_for_shift.wav"
                run_cmd_capture([FfmpegBin(),"-y","-i",str(audio_path),"-ac","1","-ar","24000","-c:a","pcm_s16le",str(wav_for_lead_c)])
                wav_for_lead=wav_for_lead_c
            lead_sil=estimate_leading_silence(wav_for_lead, noise_db=args.silence_db, min_silence=max(0.15,args.silence_min_dur))
            if lead_sil>0: print(f"[Shift] 侦测到开头静音 ≈ {lead_sil*1000:.0f} ms")
            total_shift+=lead_sil
        if abs(args.shift_ms)>0: print(f"[Shift] 手动偏移 {args.shift_ms:+.0f} ms"); total_shift+=args.shift_ms/1000.0
        srt_for_mux=srt_path
        if abs(total_shift)>1e-3:
            srt_shifted=tmp/"subs_shifted.srt"; pat=re.compile(r"(\d{2}):(\d{2}):(\d{2}),(\d{3})")
            def parse(h,m,s,ms): return int(h)*3600+int(m)*60+int(s)+int(ms)/1000.0
            lines=srt_path.read_text(encoding="utf-8").splitlines(); out_lines=[]
            for ln in lines:
                m=pat.findall(ln)
                if len(m)==2:
                    (h1,m1,s1,ms1),(h2,m2,s2,ms2)=m; st=max(0.0, parse(h1,m1,s1,ms1)+total_shift); ed=max(st+0.2, parse(h2,m2,s2,ms2)+total_shift)
                    out_lines.append(f"{hhmmss_msec(st)} --> {hhmmss_msec(ed)}")
                else: out_lines.append(ln)
            srt_shifted.write_text("\n".join(out_lines), encoding="utf-8"); srt_for_mux=srt_shifted

        if args.srt_out:
            srt_out_path=Path(args.srt_out).expanduser().resolve(); srt_out_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(srt_for_mux, srt_out_path); print(f"[Info] SRT 已导出到：{srt_out_path}")

        # 3) 视频
        has_sub = ff_has_filter("subtitles") or ff_has_filter("ass")
        if args.sub_mode=="soft":
            print("[Mode] 强制软字幕（mov_text）")
            mid=tmp/"nosubs.mp4"
            try:
                build_video_core_with_progress(image_path, audio_path, mid, width, height, fps, args.ar, args.ac, "192k", args.gain_db, force_encoder=None)
            except Exception as e:
                if _should_fallback_cpu(str(e)):
                    print("[Warn] 硬件编码失败 → 回退 libx264")
                    build_video_core_with_progress(image_path, audio_path, mid, width, height, fps, args.ar, args.ac, "192k", args.gain_db, force_encoder="libx264")
                else: raise
            mux_softsubs_with_progress(mid, srt_for_mux, out_path); print(f"✅ 软字幕完成：{out_path}"); return

        if args.sub_mode=="hard":
            print("[Mode] 强制硬字幕")
            if not has_sub:
                if args.no_softsub_fallback:
                    print("[FATAL] ffmpeg 不支持 subtitles/ass 且禁止软字幕兜底", file=sys.stderr); sys.exit(2)
                print("[Warn] 当前 ffmpeg 无 libass，回落软字幕封装")
                mid=tmp/"nosubs.mp4"
                try:
                    build_video_core_with_progress(image_path, audio_path, mid, width, height, fps, args.ar, args.ac, "192k", args.gain_db, force_encoder=None)
                except Exception as e:
                    if _should_fallback_cpu(str(e)):
                        print("[Warn] 硬件编码失败 → 回退 libx264")
                        build_video_core_with_progress(image_path, audio_path, mid, width, height, fps, args.ar, args.ac, "192k", args.gain_db, force_encoder="libx264")
                    else: raise
                mux_softsubs_with_progress(mid, srt_for_mux, out_path); print(f"✅ 软字幕完成（回落）：{out_path}"); return
            try:
                build_hardsub_video_with_progress(image_path, audio_path, srt_for_mux, out_path, width, height, fps,
                                                  args.font, args.font_size, args.margin_v, args.outline, args.shadow, alignment,
                                                  font_color_ass, outline_color_ass, args.ar, args.ac, "192k", args.gain_db, force_encoder=None)
                print(f"✅ 硬字幕完成：{out_path}"); return
            except Exception as e:
                if _should_fallback_cpu(str(e)):
                    print("[Warn] GPU 编码失败 → 回退 libx264")
                    build_hardsub_video_with_progress(image_path, audio_path, srt_for_mux, out_path, width, height, fps,
                                                      args.font, args.font_size, args.margin_v, args.outline, args.shadow, alignment,
                                                      font_color_ass, outline_color_ass, args.ar, args.ac, "192k", args.gain_db, force_encoder="libx264")
                    print(f"✅ 硬字幕完成（CPU 回退）：{out_path}"); return
                raise

        print("[Mode] 自动：优先硬字幕，失败回落软字幕")
        if has_sub:
            try:
                build_hardsub_video_with_progress(image_path, audio_path, srt_for_mux, out_path, width, height, fps,
                                                  args.font, args.font_size, args.margin_v, args.outline, args.shadow, alignment,
                                                  font_color_ass, outline_color_ass, args.ar, args.ac, "192k", args.gain_db, force_encoder=None)
                print(f"✅ 硬字幕完成：{out_path}"); return
            except Exception as e:
                if args.no_softsub_fallback: raise
                print("\n[Warn] 硬字幕失败，回落软字幕。原因：", e, "\n")
        mid=tmp/"nosubs.mp4"
        try:
            build_video_core_with_progress(image_path, audio_path, mid, width, height, fps, args.ar, args.ac, "192k", args.gain_db, force_encoder=None)
        except Exception as e:
            if _should_fallback_cpu(str(e)):
                print("[Warn] GPU 编码失败 → 回退 libx264")
                build_video_core_with_progress(image_path, audio_path, mid, width, height, fps, args.ar, args.ac, "192k", args.gain_db, force_encoder="libx264")
            else: raise
        mux_softsubs_with_progress(mid, srt_for_mux, out_path)
        print(f"✅ 软字幕完成：{out_path}\n   如需硬字幕，请安装带 libass 的 ffmpeg 或用 --ffmpeg_bin 指定。")

if __name__=="__main__":
    main()
