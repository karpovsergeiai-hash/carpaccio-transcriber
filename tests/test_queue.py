import sys,time,tempfile,threading
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import gui
import json, os
from unittest.mock import patch
errors=[]
gui.messagebox.showinfo=lambda *a,**k:errors.append(('unexpected info',a))
gui.messagebox.showerror=lambda *a,**k:errors.append(('unexpected error',a))
with tempfile.TemporaryDirectory() as tmp:
    gui.OUTPUT_DIR = Path(tmp) / "results"
    class App(gui.TranscriberApp):
        CONFIG_DIR=Path(tmp)
        CONFIG_PATH=Path(tmp)/'config.json'
        def _build_ui(self):
            self.withdraw()
            super()._build_ui()
        def _detect_device_async(self):pass
        def _get_duration(self,path):return 1
        def _get_audio_info(self,path):return None
        def _run_worker(self, stage):
            self.active+=1
            self.max_active=max(self.active,self.max_active)
            self.started.append(self._job['input'].name)
            time.sleep(.05)
            if not self._batch_stop and self._job['input'].stem != 'bad':
                (stage/(self._job['input'].stem+'.txt')).write_text('test')
                self.last_output_path=gui.publish_transcript(stage, self._job['output'])
                self._job_success=True
            self.active-=1
    app=App()
    app.active=app.max_active=0
    app.started=[]
    app.report_callback_exception=lambda *a:errors.append(a)
    paths=[Path(tmp)/name for name in ('first.wav','bad.wav','last.wav')]
    for p in paths:p.touch()
    def finish():
        deadline=time.monotonic()+10
        while app._batch_active and time.monotonic()<deadline:
            app.update();time.sleep(.01)
        assert not app._batch_active,'timeout'
    try:
        app._add_files(paths+[paths[0]])
        assert len(app.file_queue)==3
        app._start_transcription();finish()
        assert app.started==['first.wav','bad.wav','last.wav'],app.started
        assert [r['status'] for r in app.queue_results]==['Готово','Ошибка','Готово']
        assert app.max_active==1
        assert app.last_output_path.name=='last.txt'
        folder = app.last_output_path.parent
        assert folder.parent == gui.OUTPUT_DIR
        assert app.queue_results[0]['output'].parent == folder
        assert sorted(p.name for p in folder.iterdir()) == ['first.txt', 'last.txt']
        app.started=[]
        app._start_transcription();app._stop_queue();finish()
        assert app.started==['first.wav']
        assert app.queue_results[0]['status']=='Остановлено'
        assert app._batch_folder != folder
        app._clear_queue()
        other = Path(tmp) / 'ещё одна папка' / 'first.mp3'
        other.parent.mkdir()
        other.touch()
        app._add_files([paths[0], other])
        app._start_transcription();finish()
        assert [r['output'].name for r in app.queue_results] == ['first.txt', 'first (2).txt']
        assert all(r['output'].parent == app._batch_folder for r in app.queue_results)
        assert app._batch_folder != folder
        app._clear_queue()
        assert not app.file_queue and app.current_file is None
        assert app.bottom_bar.master is app
        assert app.transcribe_btn.master.master is app.bottom_bar
        assert app.status_label.master is app.bottom_bar
        with patch.dict(os.environ, {cfg["env_key"]: "" for cfg in gui.PROVIDERS.values()}):
            app.mode_var.set("API (облако)")
            app._on_mode_changed(app.mode_var.get())
            for label, provider in gui.API_PROVIDERS.items():
                app.api_provider_var.set(label)
                app._on_api_provider_changed(label)
                assert not app.api_key_entry.get()
                assert app.api_plan.cget("text") == gui.PROVIDERS[provider]["limits"]
                with patch.object(gui.webbrowser, "open") as browser:
                    app._open_api_url()
                    browser.assert_called_once_with(gui.PROVIDERS[provider]["keys"], new=2)
                app.api_key_entry.insert(0, "fake-key")
                app._save_config()
                assert "fake-key" not in app.CONFIG_PATH.read_text(encoding="utf-8")
            app._save_api_key()
            assert json.loads(app.CONFIG_PATH.read_text(encoding="utf-8"))["api_keys"] == {"assemblyai":"fake-key"}
            app.api_provider_var.set(gui.PROVIDERS["groq"]["name"])
            app._load_api_key()
            assert not app.api_key_entry.get()
            os.environ["GROQ_API_KEY"] = "fake-env"
            app._load_api_key()
            assert app.api_key_entry.get()=="fake-env"
            app._save_config()
            assert "fake-env" not in app.CONFIG_PATH.read_text(encoding="utf-8")
        assert not errors,errors
        print('PASS: deduplication, sequential queue, error continuation, cancellation, reset, fixed actions')
    finally:app._on_close()
