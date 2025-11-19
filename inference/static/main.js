// inference/static/main.js
const fileInput = document.getElementById("fileInput");
const submitBtn = document.getElementById("submitBtn");
const progressEl = document.getElementById("progress");
const resultEl = document.getElementById("result");
const labelText = document.getElementById("labelText");
const scoreText = document.getElementById("scoreText");
const imageContainer = document.getElementById("imageContainer");

submitBtn.onclick = async () => {
  const file = fileInput.files[0];
  if (!file) {
    alert("Choose an audio file first.");
    return;
  }

  progressEl.innerText = "Uploading and processing...";
  submitBtn.disabled = true;

  const form = new FormData();
  form.append("file", file, file.name);

  try {
    const res = await fetch("/predict", {
      method: "POST",
      body: form
    });

    if (!res.ok) {
      const txt = await res.text();
      alert("Server error: " + res.status + " - " + txt);
      progressEl.innerText = "";
      submitBtn.disabled = false;
      return;
    }

    const data = await res.json();
    labelText.innerText = data.label;
    scoreText.innerText = (data.score).toString();
    imageContainer.innerHTML = "";

    if (data.gradcam_url) {
      const img = document.createElement("img");
      img.src = data.gradcam_url;
      img.alt = "Grad-CAM overlay";
      imageContainer.appendChild(img);
    }

    resultEl.style.display = "block";
    progressEl.innerText = "Done.";
  } catch (err) {
    alert("Network error: " + err);
    progressEl.innerText = "";
  } finally {
    submitBtn.disabled = false;
  }
};
