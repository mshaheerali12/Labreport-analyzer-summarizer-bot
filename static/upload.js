const uploadBtn = document.getElementById("uploadBtn");
const fileInput = document.getElementById("fileInput");
const loading = document.getElementById("loading");
const resultBox = document.getElementById("result");

uploadBtn.addEventListener("click", async () => {
    if (!fileInput.files.length) {
        alert("Please select an image first");
        return;
    }

    loading.style.display = "block";
    resultBox.value = "";

    const formData = new FormData();
    formData.append("file", fileInput.files[0]);

    try {
        const res = await fetch("http://127.0.0.1:8000/upload", {
            method: "POST",
            body: formData
        });

        const data = await res.json();

        // Show structured output nicely
  if (data.type === "medical_image_analysis") {
    // Vision output → plain text
    resultBox.value = data.analysis;
}
else if (data.type === "lab_report") {
    // Show summary nicely (no JSON)
    resultBox.value = data.analysis || data.summary;
}
else {
    // Fallback
    resultBox.value = JSON.stringify(data, null, 2);
}

    } catch (err) {
        alert("Error processing image");
    }

    loading.style.display = "none";
});
