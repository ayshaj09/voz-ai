import torch
print(f"Is CUDA (GPU) Available? {torch.cuda.is_available()}")

print("Loading Kokoro...")
from kokoro import KPipeline
import soundfile as sf

# Test local synthesis
pipeline = KPipeline(lang_code='a')
generator = pipeline("Hello! Testing local audio generation.", voice='af_bella', speed=1)
for i, (gs, ps, audio) in enumerate(generator):
    sf.write("test_output.wav", audio, 24000)
print("Saved test_output.wav successfully!")