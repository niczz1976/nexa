const API_BASE_URL = "http://127.0.0.1:8000";

const backendStatusEl = document.getElementById("backend-status");
const uploadForm = document.getElementById("upload-form");
const fileInput = document.getElementById("file-input");
const selectedFileNameEl = document.getElementById("selected-file-name");
const uploadBtn = document.getElementById("upload-btn");
const uploadLoadingEl = document.getElementById("upload-loading");
const uploadFeedbackEl = document.getElementById("upload-feedback");
const indexedListEl = document.getElementById("indexed-list");

const chatForm = document.getElementById("chat-form");
const questionInput = document.getElementById("question-input");
const sendBtn = document.getElementById("send-btn");
const chatMessagesEl = document.getElementById("chat-messages");
const chatLoadingEl = document.getElementById("chat-loading");
const chatErrorEl = document.getElementById("chat-error");

function showFeedback(element, message, isError = false) {
  element.textContent = message;
  element.classList.remove("hidden");
  element.classList.toggle("error", isError);
}

function hideElement(element) {
  element.classList.add("hidden");
}

function showElement(element) {
  element.classList.remove("hidden");
}

function appendMessage(role, text, sources = []) {
  const wrapper = document.createElement("div");
  wrapper.className = `message ${role === "user" ? "user-message" : "bot-message"}`;

  const bubble = document.createElement("div");
  bubble.className = "message-bubble";
  bubble.textContent = text;
  wrapper.appendChild(bubble);

  if (role === "bot" && Array.isArray(sources) && sources.length > 0) {
    const uniqueSources = [...new Set(sources.map((s) => `${s.source} (chunk ${s.chunk_index})`))];
    const sourcesDiv = document.createElement("div");
    sourcesDiv.className = "sources-list";
    sourcesDiv.textContent = `Sources: ${uniqueSources.join(", ")}`;
    wrapper.appendChild(sourcesDiv);
  }

  chatMessagesEl.appendChild(wrapper);
  chatMessagesEl.scrollTop = chatMessagesEl.scrollHeight;
}

function renderIndexedDocuments(documents) {
  indexedListEl.innerHTML = "";

  if (!Array.isArray(documents) || documents.length === 0) {
    const emptyItem = document.createElement("li");
    emptyItem.className = "empty-note";
    emptyItem.textContent = "No files indexed yet.";
    indexedListEl.appendChild(emptyItem);
    return;
  }

  documents.forEach((doc) => {
    const item = document.createElement("li");
    item.textContent = `${doc.filename} — ${doc.chunks} chunk(s)`;
    indexedListEl.appendChild(item);
  });
}

async function refreshIndexedDocuments() {
  try {
    const response = await fetch(`${API_BASE_URL}/documents`);
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }
    const data = await response.json();
    renderIndexedDocuments(data.documents || []);
  } catch (err) {
    console.warn("Could not refresh indexed documents:", err.message);
  }
}

async function checkBackendHealth() {
  try {
    const response = await fetch(`${API_BASE_URL}/health`);
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }
    backendStatusEl.textContent = "Backend Online";
    backendStatusEl.className = "status-pill status-online";
    await refreshIndexedDocuments();
  } catch (err) {
    backendStatusEl.textContent = "Backend Offline";
    backendStatusEl.className = "status-pill status-offline";
  }
}

fileInput.addEventListener("change", () => {
  if (fileInput.files && fileInput.files.length > 0) {
    selectedFileNameEl.textContent = fileInput.files[0].name;
  } else {
    selectedFileNameEl.textContent = "Choose a document file...";
  }
});

uploadForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  hideElement(uploadFeedbackEl);

  if (!fileInput.files || fileInput.files.length === 0) {
    showFeedback(uploadFeedbackEl, "Please select a .pdf, .docx, or .txt file first.", true);
    return;
  }

  const file = fileInput.files[0];
  const formData = new FormData();
  formData.append("file", file);

  uploadBtn.disabled = true;
  showElement(uploadLoadingEl);

  try {
    const response = await fetch(`${API_BASE_URL}/upload`, {
      method: "POST",
      body: formData,
    });

    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || `Upload failed with status ${response.status}`);
    }

    showFeedback(
      uploadFeedbackEl,
      `Indexed "${data.filename}" (${data.chunks_added} chunk(s); ${data.total_vectors_in_faiss} total vectors in FAISS).`,
      false
    );
    await refreshIndexedDocuments();
    fileInput.value = "";
    selectedFileNameEl.textContent = "Choose a document file...";
    checkBackendHealth();
  } catch (err) {
    showFeedback(uploadFeedbackEl, `Upload error: ${err.message}`, true);
  } finally {
    uploadBtn.disabled = false;
    hideElement(uploadLoadingEl);
  }
});

chatForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  hideElement(chatErrorEl);

  const question = questionInput.value.trim();
  if (!question) {
    showFeedback(chatErrorEl, "Please enter a question before sending.", true);
    return;
  }

  appendMessage("user", question);
  questionInput.value = "";
  questionInput.disabled = true;
  sendBtn.disabled = true;
  showElement(chatLoadingEl);

  try {
    const response = await fetch(`${API_BASE_URL}/chat`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        question: question,
        top_k: 3,
      }),
    });

    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || `Chat failed with status ${response.status}`);
    }

    appendMessage("bot", data.answer, data.sources);
  } catch (err) {
    showFeedback(chatErrorEl, `Chat error: ${err.message}`, true);
  } finally {
    hideElement(chatLoadingEl);
    questionInput.disabled = false;
    sendBtn.disabled = false;
    questionInput.focus();
  }
});

checkBackendHealth();