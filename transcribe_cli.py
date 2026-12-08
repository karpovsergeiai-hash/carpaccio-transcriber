"""Command-line launcher sharing the GUI's supported local models and cache."""
import argparse
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from transcriber_runtime import ROOT, MODELS_DIR, configure, check_model_ready

def main():
    configure()
    engines={
        'gigaam-v3-e2e-rnnt':'transcribe_gigaam.py',
        'whisper-large-v3':'transcribe_whisper.py',
        'whisper-large-v3-turbo':'transcribe_whisper.py',
        'whisper-podlodka':'transcribe_whisper.py',
    }
    parser=argparse.ArgumentParser(description='Локальная транскрибация. По умолчанию GigaAM v3.')
    parser.add_argument('input')
    parser.add_argument('--model',choices=list(engines),default='gigaam-v3-e2e-rnnt')
    parser.add_argument('--output',default=None,help='Папка результатов; каждый запуск в отдельной подпапке')
    parser.add_argument('--prompt',default='')
    args=parser.parse_args()
    source=Path(args.input).resolve()
    if not source.is_file():parser.error(f'Файл не найден: {source}')
    try:check_model_ready(args.model)
    except RuntimeError as exc:parser.error(str(exc))
    output=Path(args.output) if args.output else Path('C:/Transcriptions') if sys.platform=='win32' else Path.home()/'Transcriptions'
    output=output/(source.stem+'_'+datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
    cmd=[sys.executable,str(ROOT/engines[args.model]),str(source),'--model',args.model,
         '--cache',str(MODELS_DIR),'--output',str(output)]
    if args.model.startswith('whisper-'):cmd+=['--lang','ru']
    if args.prompt and args.model!='gigaam-v3-e2e-rnnt':cmd+=['--prompt',args.prompt]
    os.environ['PYTHONUNBUFFERED']='1'
    return subprocess.call(cmd)

if __name__=='__main__':sys.exit(main())
