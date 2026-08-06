import yt_dlp
from pydub import AudioSegment
import os

Down_Dir = 'downloads' 
os.makedirs(Down_Dir, exist_ok = True)

def download_YT_audio(url: str):
    output_path = os.path.join(Down_Dir, '%(title)s.%(ext)s')
    ydl_opts = {
        'format': 'bestaudio/best',
        'outtmpl': output_path,
        'windowsfilenames': True,
        'postprocessors': [
            {
                'key': 'FFmpegExtractAudio',
                'preferredcodec': 'mp3',
                'preferredquality': '192',
            }
        ]
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info_dict = ydl.extract_info(url, download=True)
        raw_filename = ydl.prepare_filename(info_dict)
       
        base, _ = os.path.splitext(raw_filename)
        return base + '.mp3'


def convert_to_wav(input_file:str):
    output_file = os.path.splitext(input_file)[0] + '.wav'
    audio = AudioSegment.from_file(input_file)
    audio.export(output_file, format='wav')
    return output_file


def audio_chunks(wavpath:str, chuck_length:int=10)-> list:
    audio = AudioSegment.from_wav(wavpath)
    chunk = chuck_length*60*1000 #Conversion into ms 
    chunks =[]
    for i, start in enumerate (range(0, len(audio), chunk)):
        end = start + chunk
        chunk_audio = audio[start:end]
        chunk_filename = f"{os.path.splitext(wavpath)[0]}_chunk_{i}.wav"
        chunk_audio.export(chunk_filename, format='wav')
        chunks.append(chunk_filename)
    return chunks
def process_audio(url:str)->list:
    if url.startswith('http://') or url.startswith('https://'):
        mpp3_file = download_YT_audio(url)
        wav_file = convert_to_wav(mpp3_file)
    else:
        wav_file = convert_to_wav(url)
    chunks = audio_chunks(wav_file)      
    return chunks