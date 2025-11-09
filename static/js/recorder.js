// static/js/recorder.js
// Records audio (MediaStream), gathers chunks, converts any Blob -> WAV in-browser,
// and posts WAV to /predict. Works across browsers including Firefox.

let mediaRecorder;
let recordedChunks = [];

const recordBtn = document.getElementById('recordBtn');
const stopBtn = document.getElementById('stopBtn');
const recStatus = document.getElementById('recStatus');
const resultCard = document.getElementById('resultCard');
const resultText = document.getElementById('resultText');
const rawJson = document.getElementById('rawJson');
const uploadForm = document.getElementById('uploadForm');
const fileInput = document.getElementById('fileInput');

recordBtn.onclick = async () => {
  recordedChunks = [];
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    // Prefer WAV if supported; otherwise fallback to default
    let options = {};
    try {
      options = { mimeType: 'audio/wav' };
      // test support
      const m = new MediaRecorder(stream, options);
      m.onerror = () => {};
      // if constructed successfully, use it
      mediaRecorder = new MediaRecorder(stream, options);
    } catch (e) {
      // fallback: let browser decide (likely webm/ogg)
      mediaRecorder = new MediaRecorder(stream);
    }

    mediaRecorder.ondataavailable = e => {
      if (e.data && e.data.size > 0) recordedChunks.push(e.data);
    };
    mediaRecorder.onstart = () => {
      recStatus.innerText = "Recording...";
      recordBtn.disabled = true;
      stopBtn.disabled = false;
    };
    mediaRecorder.start();

    // auto stop after 6 seconds
    setTimeout(() => {
      if (mediaRecorder && mediaRecorder.state === "recording") mediaRecorder.stop();
    }, 6000);
  } catch (err) {
    alert("Microphone access denied or not supported: " + err.message);
  }
};

stopBtn.onclick = () => {
  if (mediaRecorder) {
    mediaRecorder.stop();
    recStatus.innerText = "Processing...";
    recordBtn.disabled = false;
    stopBtn.disabled = true;
  }
};

// convert any audio Blob to WAV using WebAudio API
async function blobToWavBlob(inputBlob, targetSampleRate = 16000) {
  // read blob as arrayBuffer
  const arrayBuffer = await inputBlob.arrayBuffer();

  // decode audio data
  const audioContext = new (window.OfflineAudioContext || window.webkitOfflineAudioContext)(1, 1, 44100);
  let decoded;
  try {
    // Use decodeAudioData from a temporary AudioContext
    const decodeCtx = new (window.AudioContext || window.webkitAudioContext)();
    decoded = await decodeCtx.decodeAudioData(arrayBuffer.slice(0));
    decodeCtx.close && decodeCtx.close();
  } catch (e) {
    // try OfflineAudioContext decode as fallback
    try {
      decoded = await audioContext.decodeAudioData(arrayBuffer.slice(0));
    } catch (err) {
      throw new Error("Could not decode audio blob in browser: " + err.message);
    }
  }

  // get channel data (take first channel)
  const channelData = decoded.getChannelData(0);

  // resample if needed
  const srcRate = decoded.sampleRate;
  let samples = channelData;
  if (srcRate !== targetSampleRate) {
    // simple resample using offline context
    const offlineCtx = new (window.OfflineAudioContext || window.webkitOfflineAudioContext)(1, Math.ceil(channelData.length * targetSampleRate / srcRate), targetSampleRate);
    const buffer = offlineCtx.createBuffer(1, channelData.length, srcRate);
    buffer.copyToChannel(channelData, 0);
    const src = offlineCtx.createBufferSource();
    src.buffer = buffer;
    src.connect(offlineCtx.destination);
    src.start(0);
    const rendered = await offlineCtx.startRendering();
    samples = rendered.getChannelData(0);
  }

  // encode to WAV (16-bit PCM)
  function floatTo16BitPCM(output, offset, input) {
    for (let i = 0; i < input.length; i++, offset += 2) {
      let s = Math.max(-1, Math.min(1, input[i]));
      s = s < 0 ? s * 0x8000 : s * 0x7fff;
      output.setInt16(offset, s, true);
    }
  }

  function writeString(view, offset, string) {
    for (let i = 0; i < string.length; i++) {
      view.setUint8(offset + i, string.charCodeAt(i));
    }
  }

  const numChannels = 1;
  const sampleRate = targetSampleRate;
  const bitsPerSample = 16;
  const bytesPerSample = bitsPerSample / 8;
  const blockAlign = numChannels * bytesPerSample;
  const byteRate = sampleRate * blockAlign;
  const dataSize = samples.length * bytesPerSample;
  const buffer = new ArrayBuffer(44 + dataSize);
  const view = new DataView(buffer);

  /* RIFF identifier */
  writeString(view, 0, 'RIFF');
  /* file length */
  view.setUint32(4, 36 + dataSize, true);
  /* RIFF type */
  writeString(view, 8, 'WAVE');
  /* format chunk identifier */
  writeString(view, 12, 'fmt ');
  /* format chunk length */
  view.setUint32(16, 16, true);
  /* sample format (raw) */
  view.setUint16(20, 1, true);
  /* channel count */
  view.setUint16(22, numChannels, true);
  /* sample rate */
  view.setUint32(24, sampleRate, true);
  /* byte rate (sample rate * block align) */
  view.setUint32(28, byteRate, true);
  /* block align (channel count * bytes per sample) */
  view.setUint16(32, blockAlign, true);
  /* bits per sample */
  view.setUint16(34, bitsPerSample, true);
  /* data chunk identifier */
  writeString(view, 36, 'data');
  /* data chunk length */
  view.setUint32(40, dataSize, true);

  floatTo16BitPCM(view, 44, samples);

  const wavBlob = new Blob([view], { type: 'audio/wav' });
  return wavBlob;
}

// When recorder stops, convert data to WAV and send
if (typeof MediaRecorder !== "undefined") {
  const origStop = MediaRecorder.prototype.stop;
  MediaRecorder.prototype.stop = function () {
    this.addEventListener('stop', async () => {
      try {
        const rawBlob = new Blob(recordedChunks, { type: recordedChunks[0]?.type || 'application/octet-stream' });
        // If already WAV, send directly
        if (rawBlob.type === 'audio/wav' || rawBlob.type === 'audio/wave' || rawBlob.type === 'audio/x-wav') {
          await sendBlob(rawBlob);
        } else {
          // convert to wav
          recStatus.innerText = "Converting to WAV...";
          const wav = await blobToWavBlob(rawBlob, 16000);
          await sendBlob(wav);
        }
      } catch (err) {
        recStatus.innerText = "Error converting audio: " + err.message;
      }
    }, { once: true });
    origStop.apply(this);
  };
}

async function sendBlob(blob) {
  recStatus.innerText = "Uploading and predicting...";
  resultCard.classList.add('d-none');
  try {
    const resp = await fetch('/predict', {
      method: 'POST',
      body: blob
    });
    const data = await resp.json();
    if (resp.ok) {
      resultCard.classList.remove('d-none');
      resultText.innerText = `${data.label_text} — risk ${data.risk_score}% (matched features: ${data.matched_features_count})`;
      rawJson.innerText = JSON.stringify(data, null, 2);
      recStatus.innerText = "Done";
    } else {
      recStatus.innerText = "Error: " + (data.error || resp.statusText);
      rawJson.innerText = JSON.stringify(data, null, 2);
    }
  } catch (err) {
    recStatus.innerText = "Upload failed: " + err.message;
  }
}

// Upload form (file input) — if user uploads non-wav, try to convert client-side before sending
uploadForm.addEventListener('submit', async (e) => {
  e.preventDefault();
  const file = fileInput.files[0];
  if (!file) {
    alert("Choose file first");
    return;
  }
  recStatus.innerText = "Preparing file...";
  try {
    let sendFile = file;
    if (!file.type.startsWith('audio/wav')) {
      // convert to wav in browser
      recStatus.innerText = "Converting uploaded file to WAV in browser...";
      sendFile = await (async () => {
        // reuse blobToWavBlob which decodes and re-encodes
        return await blobToWavBlob(file, 16000);
      })();
    }
    recStatus.innerText = "Uploading file...";
    const form = new FormData();
    form.append('audio_data', sendFile, 'upload.wav');
    const resp = await fetch('/predict', { method: 'POST', body: form });
    const data = await resp.json();
    if (resp.ok) {
      resultCard.classList.remove('d-none');
      resultText.innerText = `${data.label_text} — risk ${data.risk_score}% (matched features: ${data.matched_features_count})`;
      rawJson.innerText = JSON.stringify(data, null, 2);
      recStatus.innerText = "Done";
    } else {
      recStatus.innerText = "Error: " + (data.error || resp.statusText);
      rawJson.innerText = JSON.stringify(data, null, 2);
    }
  } catch (err) {
    recStatus.innerText = "Upload failed: " + err.message;
    console.error(err);
  }
});
