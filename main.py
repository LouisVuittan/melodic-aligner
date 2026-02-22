import os
import subprocess
import tempfile
import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import stable_whisper

# 로깅 설정
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="AI Vocal Forced Alignment Server")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AlignRequest(BaseModel):
    video_id: str
    lyrics: str
    language: str = "ja"


class Segment(BaseModel):
    text: str
    start: float
    end: float


class AlignResponse(BaseModel):
    success: bool
    segments: list[Segment] = []
    language: str = ""
    error: str = ""


logger.info("Whisper 모델 로딩 중...")
align_model = stable_whisper.load_model('base', device='cpu')
logger.info("Whisper 모델 로딩 완료!")


@app.post("/api/align", response_model=AlignResponse)
async def align_lyrics(request: AlignRequest):
    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)

            # ==========================================
            # 1. 오디오 다운로드 (yt-dlp)
            # ==========================================
            logger.info(f"[1/3] 유튜브 오디오 다운로드 시작: {request.video_id}")
            audio_path = temp_path / "audio.wav"

            download_cmd = [
                "yt-dlp",
                "-x", "--audio-format", "wav",
                "-o", str(temp_path / "audio.%(ext)s"),
                f"https://www.youtube.com/watch?v={request.video_id}",
                "--no-warnings", "--quiet"
            ]
            subprocess.run(download_cmd, capture_output=True, check=True)

            if not audio_path.exists():
                audio_path = list(temp_path.glob("audio.*"))[0]
            logger.info("[1/3] 다운로드 완료.")

            # ==========================================
            # 2. 보컬 분리 (MP3로 저장하여 에러 회피)
            # ==========================================
            logger.info("[2/3] Demucs 보컬 추출 시작 (MP3로 안전하게 저장 중...)")

            demucs_cmd = [
                "demucs",
                "--two-stems=vocals",
                "-n", "htdemucs",
                "--mp3",
                "-o", str(temp_path),
                "-d", "cpu",
                str(audio_path)
            ]

            subprocess.run(demucs_cmd, capture_output=True, text=True, check=True)

            vocals_path = temp_path / "htdemucs" / audio_path.stem / "vocals.mp3"

            if not vocals_path.exists():
                raise Exception("보컬 추출 결과 파일을 찾을 수 없습니다.")
            logger.info("[2/3] 보컬 추출 및 MP3 저장 성공!")

            # ==========================================
            # 3. Whisper 강제 정렬 (stable-ts)
            # ==========================================
            logger.info("[3/3] Whisper 강제 정렬 시작...")

            # 원본 가사를 리스트로 분리해 둡니다
            lyrics_lines = [line.strip() for line in request.lyrics.split("\n") if line.strip()]
            clean_lyrics = "\n".join(lyrics_lines)

            # 💡 vad=True 옵션을 켜서 '간주(노래 안 부르는 부분)'를 타임스탬프에서 완벽히 도려냅니다!
            result = align_model.align(
                str(vocals_path),
                clean_lyrics,
                language=request.language,
                vad=True  # <--- 이 마법의 스위치를 추가해 주세요!
            )

            # ------------------------------------------------
            # 💡 핵심! 뭉쳐진 타임스탬프를 원본 줄 단위로 예쁘게 찢어발기기
            # ------------------------------------------------
            logger.info("가사 줄바꿈 복원 작업 중...")

            # ------------------------------------------------
            # 💡 수정판: 내부 데이터를 건드리지 않고, 꺼낼 때 안전하게 자르기!
            # ------------------------------------------------
            logger.info("가사 줄바꿈 복원 및 무음 컷팅 작업 중...")

            # 1. AI가 분석한 모든 단어 데이터를 리스트로 뺍니다.
            all_words = []
            for seg in result.segments:
                for w in seg.words:
                    all_words.append(w)

            segments = []
            word_idx = 0

            # 2. 원본 가사를 한 줄씩 꺼내서 단어를 끼워 맞춥니다.
            for line in lyrics_lines:
                target_chars = line.replace(" ", "").replace("　", "")
                if not target_chars:
                    continue

                line_start = 0.0
                line_end = 0.0
                matched_chars = ""
                is_first_word = True

                while word_idx < len(all_words) and len(matched_chars) < len(target_chars):
                    w = all_words[word_idx]
                    w_text = w.word.strip().replace(" ", "").replace("\n", "").replace("　", "")

                    if w_text:
                        actual_start = w.start
                        actual_end = w.end

                        # 1. 1つの文字自体が長すぎる場合はカット
                        if actual_end - actual_start > 2.0:
                            actual_end = actual_start + 2.0

                        if is_first_word:
                            line_start = actual_start
                            line_end = actual_end
                            is_first_word = False
                        else:
                            import re
                            has_char = bool(re.search(r'[a-zA-Z0-9가-힣ぁ-んァ-ヶ\u4E00-\u9FFF]', w_text))

                            # 2. 記号だけの幻聴をカット
                            if not has_char and (actual_start - line_end > 1.5):
                                pass
                            # 3. ✨新ルール：同じ行の文字なのに1.5秒以上離れていたら幻聴とみなす！✨
                            elif actual_start - line_end > 1.5:
                                line_end = line_end + 0.2  # 時間をワープさせず、直前の時間のまま少しだけ足す
                            else:
                                line_end = actual_end

                        matched_chars += w_text

                    word_idx += 1

                if not is_first_word:
                    segments.append(Segment(
                        text=line,
                        start=round(line_start, 3),
                        end=round(line_end, 3)
                    ))

            logger.info(f"[3/3] 강제 정렬 및 줄바꿈 복원 완료! 총 {len(segments)}줄 매칭됨.")

            return AlignResponse(
                success=True,
                segments=segments,
                language=request.language
            )

    except subprocess.CalledProcessError as e:
        logger.error(f"프로세스 실행 에러: {e.stderr}")
        return AlignResponse(success=False, error=f"처리 중 오류 발생: {e.stderr}")
    except Exception as e:
        logger.error(f"에러: {e}")
        import traceback
        traceback.print_exc()
        return AlignResponse(success=False, error=str(e))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=5000)