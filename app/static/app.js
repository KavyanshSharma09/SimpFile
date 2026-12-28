const fileList = document.querySelector("#file-list");
const fileTable = document.querySelector(".file-table");
const emptyState = document.querySelector("#empty-state");
const loadingState = document.querySelector("#loading-state");
const typeFilter = document.querySelector("#type-filter");
const sortSelect = document.querySelector("#sort-select");
const fileCount = document.querySelector("#file-count");
const selectionBar = document.querySelector("#selection-bar");
const selectionCount = document.querySelector("#selection-count");
const selectAllFiles = document.querySelector("#select-all-files");
const deleteSelectedButton = document.querySelector("#delete-selected");
const filesHeading = document.querySelector("#files-heading");
const breadcrumbCurrent = document.querySelector("#breadcrumb-current");
const appAlert = document.querySelector("#app-alert");
const alertMessage = document.querySelector("#alert-message");
const memoryQuery = document.querySelector("#memory-query");
const memoryCard = document.querySelector(".memory-card");
const memoryFeedback = document.querySelector("#memory-feedback");
const lookupSubmit = document.querySelector("#lookup-submit");
const resetLookupButton = document.querySelector("#reset-lookup");
const uploadDialog = document.querySelector("#upload-dialog");
const uploadForm = document.querySelector("#upload-form");
const filePicker = document.querySelector("#file-picker");
const dropArea = document.querySelector("#drop-area");
const selectedFiles = document.querySelector("#selected-files");
const uploadFeedback = document.querySelector("#upload-feedback");
const uploadProgressRegion = document.querySelector("#upload-progress-region");
const uploadProgress = document.querySelector("#upload-progress");
const uploadProgressLabel = document.querySelector("#upload-progress-label");
const uploadProgressValue = document.querySelector("#upload-progress-value");
const submitUpload = document.querySelector("#submit-upload");
const dateFrom = document.querySelector("#date-from");
const dateTo = document.querySelector("#date-to");

let allRecords = [];
let currentView = "all";
let selectedFileIds = new Set();
let selectedUploadFiles = [];
let lastListRequest = null;

async function requestJson(path, options) {
  const response = await fetch(path, options);
  if (!response.ok) {
    let detail = `Request failed (${response.status})`;
    try {
      const payload = await response.json();
      if (payload.detail) {
        detail = payload.detail;
      }
    } catch (error) {
      if (!(error instanceof SyntaxError)) {
        throw error;
      }
    }
    throw new Error(detail);
  }
  return response.json();
}

function uploadFileWithProgress(formData, onProgress) {
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest();
    request.open("POST", "/upload");
    request.upload.addEventListener("progress", (event) => {
      if (event.lengthComputable && event.total > 0) {
        onProgress(event.loaded / event.total);
      }
    });
    request.addEventListener("load", () => {
      let payload;
      try {
        payload = JSON.parse(request.responseText);
      } catch (error) {
        if (request.status >= 200 && request.status < 300) {
          reject(error);
          return;
        }
        payload = {};
      }
      if (request.status < 200 || request.status >= 300) {
        reject(new Error(payload?.detail || `Request failed (${request.status})`));
        return;
      }
      resolve(payload);
    });
    request.addEventListener("error", () => reject(new Error("Network error while uploading file.")));
    request.addEventListener("abort", () => reject(new Error("Upload was canceled.")));
    request.send(formData);
  });
}

function showAlert(message) {
  alertMessage.textContent = message;
  appAlert.hidden = false;
}

function clearAlert() {
  appAlert.hidden = true;
  alertMessage.textContent = "";
}

function validateDateRange() {
  if (dateFrom.value && dateTo.value && dateFrom.value > dateTo.value) {
    showAlert("The start date must be on or before the end date.");
    return false;
  }
  return true;
}

function formatDate(value) {
  const parsed = new Date(value);
  if (Number.isNaN(parsed.getTime())) {
    return "Date unavailable";
  }
  return new Intl.DateTimeFormat(undefined, {
    year: "numeric",
    month: "short",
    day: "numeric",
  }).format(parsed);
}

function formatSize(bytes) {
  if (bytes < 1024) {
    return `${bytes} B`;
  }
  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(1)} KB`;
  }
  if (bytes < 1024 * 1024 * 1024) {
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  }
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

function setMemoryFeedback(message, kind = "") {
  memoryFeedback.textContent = message;
  memoryFeedback.classList.toggle("is-error", kind === "error");
  memoryFeedback.classList.toggle("is-success", kind === "success");
}

function setActiveNav(view) {
  for (const navButton of document.querySelectorAll("[data-view]")) {
    const active = navButton.dataset.view === view;
    navButton.classList.toggle("is-active", active);
    if (active) {
      navButton.setAttribute("aria-current", "page");
    } else {
      navButton.removeAttribute("aria-current");
    }
  }
}

function updateTypeOptions(records) {
  const selected = typeFilter.value;
  const extensions = [...new Set(records.map((record) => record.ext).filter(Boolean))]
    .sort((left, right) => left.localeCompare(right));
  typeFilter.replaceChildren(new Option("All types", ""));
  for (const extension of extensions) {
    typeFilter.add(new Option(extension.slice(1).toUpperCase(), extension));
  }
  if (extensions.includes(selected)) {
    typeFilter.value = selected;
  }
}

function createFileRow(record, reason = "") {
  const row = document.createElement("tr");
  const selectionCell = document.createElement("td");
  const selectionCheckbox = document.createElement("input");
  const nameCell = document.createElement("td");
  const fileCell = document.createElement("div");
  const icon = document.createElement("span");
  const nameBlock = document.createElement("span");
  const name = document.createElement("span");
  const note = document.createElement("span");
  const dateCell = document.createElement("td");
  const sizeCell = document.createElement("td");
  const actionCell = document.createElement("td");
  const download = document.createElement("a");

  row.dataset.fileId = record.id;
  selectionCell.className = "selection-column";
  selectionCheckbox.className = "file-select";
  selectionCheckbox.type = "checkbox";
  selectionCheckbox.dataset.fileId = record.id;
  selectionCheckbox.setAttribute("aria-label", `Select ${record.filename}`);
  selectionCell.append(selectionCheckbox);

  const extension = (record.ext || "").toLowerCase();
  icon.className = "file-kind";
  if (extension === ".pdf") {
    icon.classList.add("file-kind--pdf");
  } else if ([".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg"].includes(extension)) {
    icon.classList.add("file-kind--image");
  } else if ([".csv", ".xls", ".xlsx"].includes(extension)) {
    icon.classList.add("file-kind--sheet");
  } else if ([".zip", ".7z", ".rar", ".tar", ".gz"].includes(extension)) {
    icon.classList.add("file-kind--archive");
  }
  icon.textContent = extension ? extension.slice(1, 5).toUpperCase() : "FILE";
  icon.setAttribute("aria-hidden", "true");

  fileCell.className = "file-cell";
  nameBlock.className = "file-name-block";
  name.className = "file-name";
  name.textContent = record.filename;
  name.title = record.filename;
  note.className = "file-note";
  note.textContent = reason
    || record.ai_description
    || record.note
    || record.ai_description_message
    || record.index_message
    || extension
    || "File";
  nameBlock.append(name, note);
  fileCell.append(icon, nameBlock);
  nameCell.append(fileCell);

  dateCell.className = "file-date";
  dateCell.textContent = formatDate(record.uploaded_at);
  sizeCell.className = "file-size";
  sizeCell.textContent = formatSize(record.size_bytes);

  download.className = "download-link";
  download.href = `/files/${encodeURIComponent(record.id)}/download`;
  download.setAttribute("aria-label", `Download ${record.filename}`);
  download.title = "Download";
  download.innerHTML = '<svg viewBox="0 0 20 20" fill="none" aria-hidden="true"><path d="M10 3.5v9m0 0 3.2-3.2M10 12.5 6.8 9.3M4.5 13.5v2h11v-2" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>';
  actionCell.append(download);
  row.append(selectionCell, nameCell, dateCell, sizeCell, actionCell);
  return row;
}

function updateSelectionUI() {
  const checkboxes = [...fileList.querySelectorAll(".file-select")];
  for (const checkbox of checkboxes) {
    const isSelected = selectedFileIds.has(Number(checkbox.dataset.fileId));
    checkbox.checked = isSelected;
    checkbox.closest("tr").classList.toggle("is-selected", isSelected);
  }

  const selectedCount = selectedFileIds.size;
  selectionBar.hidden = selectedCount === 0;
  selectionCount.textContent = `${selectedCount} selected`;
  deleteSelectedButton.textContent = `Delete selected (${selectedCount})`;

  const selectedVisible = checkboxes.filter((checkbox) => checkbox.checked).length;
  selectAllFiles.checked = checkboxes.length > 0 && selectedVisible === checkboxes.length;
  selectAllFiles.indeterminate = selectedVisible > 0 && selectedVisible < checkboxes.length;
}

function renderRecords(records, options = {}) {
  const {
    emptyTitle = "Your library is ready",
    emptyMessage = "Add a file to start building your local library.",
  } = options;
  selectedFileIds.clear();
  selectAllFiles.checked = false;
  selectAllFiles.indeterminate = false;
  selectionBar.hidden = true;
  fileList.replaceChildren();
  fileCount.textContent = `${records.length} ${records.length === 1 ? "file" : "files"}`;
  for (const item of records) {
    const record = item.file || item;
    const row = createFileRow(record, item.reason || "");
    fileList.append(row);
  }

  const isEmpty = records.length === 0;
  fileTable.hidden = isEmpty;
  emptyState.hidden = !isEmpty;
  document.querySelector("#empty-title").textContent = emptyTitle;
  document.querySelector("#empty-message").textContent = emptyMessage;
}

function getSortedRecords() {
  const extension = typeFilter.value;
  const filtered = allRecords.filter((record) => !extension || record.ext === extension);
  if (currentView === "recent") {
    filtered.sort((left, right) => (
      new Date(right.uploaded_at).getTime() - new Date(left.uploaded_at).getTime()
    ));
    return filtered.slice(0, 10);
  }

  const [sortBy, order] = sortSelect.value.split(":");
  filtered.sort((left, right) => {
    let comparison = 0;
    if (sortBy === "filename") {
      comparison = left.filename.localeCompare(right.filename, undefined, { sensitivity: "base" });
    } else if (sortBy === "size_bytes") {
      comparison = left.size_bytes - right.size_bytes;
    } else {
      comparison = new Date(left.uploaded_at).getTime() - new Date(right.uploaded_at).getTime();
    }
    return order === "desc" ? -comparison : comparison;
  });
  return filtered;
}

async function deleteSelectedFiles() {
  const fileIds = [...selectedFileIds];
  if (fileIds.length === 0) {
    return;
  }
  const fileLabel = fileIds.length === 1 ? "file" : "files";
  if (!window.confirm(`Permanently delete ${fileIds.length} ${fileLabel}? This cannot be undone.`)) {
    return;
  }

  deleteSelectedButton.disabled = true;
  clearAlert();
  try {
    const result = await requestJson("/files", {
      method: "DELETE",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ file_ids: fileIds }),
    });
    selectedFileIds.clear();
    currentView = "all";
    setActiveNav("all");
    resetLookupButton.hidden = true;
    setMemoryFeedback(
      `Permanently deleted ${result.deleted_ids.length} ${fileLabel}.`,
      "success",
    );
    await loadFiles();
  } catch (error) {
    showAlert(`Could not delete the selected files. ${error.message}`);
  } finally {
    deleteSelectedButton.disabled = false;
    updateSelectionUI();
  }
}

function renderListView() {
  resetLookupButton.hidden = true;
  const isRecent = currentView === "recent";
  const hasDateFilter = Boolean(dateFrom.value || dateTo.value);
  const title = isRecent ? "Recent files" : "All files";
  sortSelect.disabled = isRecent;
  filesHeading.textContent = title;
  breadcrumbCurrent.textContent = title;
  renderRecords(getSortedRecords(), {
    emptyTitle: hasDateFilter
      ? "No files in this date range"
      : allRecords.length ? "No files in this view" : "Your library is ready",
    emptyMessage: hasDateFilter
      ? "Try another date range or clear the date filter."
      : allRecords.length
      ? "Try another file type or switch back to all files."
      : "Add a file to start building your local library.",
  });
}

async function loadFiles() {
  if (!validateDateRange()) {
    return;
  }
  if (currentView === "lookup") {
    currentView = "all";
    resetLookupButton.hidden = true;
    setActiveNav("all");
  }
  loadingState.hidden = false;
  fileTable.hidden = true;
  emptyState.hidden = true;
  clearAlert();
  try {
    const params = new URLSearchParams({ sort_by: "uploaded_at", order: "desc" });
    if (dateFrom.value) {
      params.set("date_from", dateFrom.value);
    }
    if (dateTo.value) {
      params.set("date_to", dateTo.value);
    }
    const records = await requestJson(`/files?${params.toString()}`);
    allRecords = records;
    updateTypeOptions(records);
    loadingState.hidden = true;
    renderListView();
  } catch (error) {
    loadingState.hidden = true;
    showAlert(`Could not load your files. ${error.message}`);
  }
}

function openUploadDialog() {
  uploadFeedback.textContent = "";
  uploadFeedback.classList.remove("is-success");
  uploadProgressRegion.hidden = true;
  uploadProgress.value = 0;
  uploadProgressValue.textContent = "0%";
  uploadProgressLabel.textContent = "Upload progress";
  if (!uploadDialog.open) {
    uploadDialog.showModal();
  }
}

function setSelectedFiles(files) {
  selectedUploadFiles = [...files];
  if (selectedUploadFiles.length === 0) {
    selectedFiles.textContent = "No files selected";
  } else if (selectedUploadFiles.length === 1) {
    selectedFiles.textContent = selectedUploadFiles[0].name;
  } else {
    selectedFiles.textContent = `${selectedUploadFiles.length} files selected`;
  }
  submitUpload.disabled = selectedUploadFiles.length === 0;
}

async function uploadSelectedFiles() {
  if (selectedUploadFiles.length === 0) {
    return;
  }

  submitUpload.disabled = true;
  submitUpload.textContent = "Adding files…";
  uploadProgressRegion.hidden = false;
  uploadProgress.value = 0;
  uploadProgressValue.textContent = "0%";
  uploadFeedback.textContent = "Uploading files to this device…";
  uploadFeedback.classList.remove("is-success");
  let uploadedCount = 0;
  const failures = [];
  const failedFiles = [];
  const descriptionNotices = [];
  const note = document.querySelector("#upload-note").value.trim();
  const filesToUpload = [...selectedUploadFiles];
  const totalFiles = filesToUpload.length;
  const totalBytes = filesToUpload.reduce((sum, file) => sum + file.size, 0);
  let completedBytes = 0;
  for (const [index, file] of filesToUpload.entries()) {
    const formData = new FormData();
    formData.append("file", file);
    if (note) {
      formData.append("note", note);
    }
    try {
      uploadProgressLabel.textContent = `Uploading ${index + 1} of ${totalFiles}: ${file.name}`;
      const record = await uploadFileWithProgress(formData, (ratio) => {
        const progress = totalBytes > 0
          ? (completedBytes + ratio * file.size) / totalBytes
          : (index + ratio) / totalFiles;
        const percent = Math.min(99, Math.floor(progress * 100));
        uploadProgress.value = percent;
        uploadProgressValue.textContent = `${percent}%`;
      });
      uploadedCount += 1;
      if (record.ai_description_status !== "ready") {
        descriptionNotices.push(
          `${file.name}: ${record.ai_description_message || "No AI description was created."}`,
        );
      }
    } catch (error) {
      failures.push(`${file.name}: ${error.message}`);
      failedFiles.push(file);
    }
    completedBytes += file.size;
    const progress = totalBytes > 0
      ? completedBytes / totalBytes
      : (index + 1) / totalFiles;
    const percent = Math.floor(progress * 100);
    uploadProgress.value = percent;
    uploadProgressValue.textContent = `${percent}%`;
  }

  uploadProgressLabel.textContent = `Finished ${totalFiles} ${totalFiles === 1 ? "file" : "files"}`;
  submitUpload.textContent = "Add files";
  setSelectedFiles(failedFiles);
  await loadFiles();

  if (failures.length > 0) {
    uploadFeedback.textContent = failures.join(" ");
    uploadFeedback.classList.remove("is-success");
    return;
  }

  uploadDialog.close();
  setSelectedFiles([]);
  filePicker.value = "";
  document.querySelector("#upload-note").value = "";
  setMemoryFeedback(
    [
      `${uploadedCount} ${uploadedCount === 1 ? "file" : "files"} added to your library.`,
      ...descriptionNotices,
    ].join(" "),
    descriptionNotices.length ? "error" : "success",
  );
}

document.querySelector("#lookup-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const query = memoryQuery.value.trim();
  if (!query) {
    memoryQuery.focus();
    return;
  }

  memoryCard.classList.add("is-searching");
  memoryCard.setAttribute("aria-busy", "true");
  lookupSubmit.disabled = true;
  lookupSubmit.textContent = "Searching…";
  setMemoryFeedback("Searching local text and file details…");
  clearAlert();
  try {
    const payload = { query };
    if (typeFilter.value) {
      payload.ext = typeFilter.value;
    }
    if (dateFrom.value) {
      payload.date_from = dateFrom.value;
    }
    if (dateTo.value) {
      payload.date_to = dateTo.value;
    }
    const result = await requestJson("/lookup", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    currentView = "lookup";
    setActiveNav(null);
    resetLookupButton.hidden = false;
    filesHeading.textContent = "AI search results";
    breadcrumbCurrent.textContent = "Find a file";
    renderRecords(result.matches, {
      emptyTitle: "No matching files",
      emptyMessage: "Unable to find the file? Try sorting by date or using manual search.",
    });
    if (result.warning) {
      setMemoryFeedback(
        `${result.matches.length} ${result.matches.length === 1 ? "local match" : "local matches"}. ${result.warning}`,
        "error",
      );
    } else {
      setMemoryFeedback(
        `${result.matches.length} ${result.matches.length === 1 ? "possible match" : "possible matches"}.`,
        result.matches.length ? "success" : "",
      );
    }
  } catch (error) {
    setMemoryFeedback(`Search could not be completed. ${error.message}`, "error");
  } finally {
    lookupSubmit.disabled = false;
    lookupSubmit.textContent = "Find file";
    memoryCard.classList.remove("is-searching");
    memoryCard.setAttribute("aria-busy", "false");
  }
});

for (const button of document.querySelectorAll("[data-view]")) {
  button.addEventListener("click", () => {
    const view = button.dataset.view;
    currentView = view;
    setActiveNav(view);
    renderListView();
  });
}

resetLookupButton.addEventListener("click", () => {
  currentView = "all";
  memoryQuery.value = "";
  resetLookupButton.hidden = true;
  setActiveNav("all");
  setMemoryFeedback(
    "Search file names, notes, local document text, and Gemini descriptions.",
  );
  renderListView();
  loadFiles();
});

typeFilter.addEventListener("change", () => {
  if (currentView === "lookup") {
    currentView = "all";
  }
  renderListView();
});

sortSelect.addEventListener("change", () => {
  if (currentView === "lookup") {
    currentView = "all";
  }
  renderListView();
});

document.querySelector("#date-filter-form").addEventListener("submit", (event) => {
  event.preventDefault();
  if (validateDateRange()) {
    loadFiles();
  }
});

document.querySelector("#clear-date-filter").addEventListener("click", () => {
  dateFrom.value = "";
  dateTo.value = "";
  loadFiles();
});

document.querySelector("#refresh-button").addEventListener("click", loadFiles);
document.querySelector("#retry-button").addEventListener("click", loadFiles);
fileList.addEventListener("change", (event) => {
  const checkbox = event.target.closest(".file-select");
  if (!checkbox) {
    return;
  }
  const fileId = Number(checkbox.dataset.fileId);
  if (checkbox.checked) {
    selectedFileIds.add(fileId);
  } else {
    selectedFileIds.delete(fileId);
  }
  updateSelectionUI();
});
selectAllFiles.addEventListener("change", () => {
  for (const checkbox of fileList.querySelectorAll(".file-select")) {
    const fileId = Number(checkbox.dataset.fileId);
    if (selectAllFiles.checked) {
      selectedFileIds.add(fileId);
    } else {
      selectedFileIds.delete(fileId);
    }
  }
  updateSelectionUI();
});
deleteSelectedButton.addEventListener("click", deleteSelectedFiles);
document.querySelector("#upload-main").addEventListener("click", openUploadDialog);
document.querySelector("#sidebar-upload").addEventListener("click", openUploadDialog);
document.querySelector("#empty-upload").addEventListener("click", openUploadDialog);
document.querySelector("#close-dialog").addEventListener("click", () => uploadDialog.close());
document.querySelector("#cancel-upload").addEventListener("click", () => uploadDialog.close());
document.querySelector("#choose-files").addEventListener("click", () => filePicker.click());

filePicker.addEventListener("change", () => {
  setSelectedFiles(filePicker.files || []);
});

for (const eventName of ["dragenter", "dragover"]) {
  dropArea.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropArea.classList.add("is-dragging");
  });
}

for (const eventName of ["dragleave", "drop"]) {
  dropArea.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropArea.classList.remove("is-dragging");
  });
}

dropArea.addEventListener("drop", (event) => {
  setSelectedFiles(event.dataTransfer.files);
});

uploadForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  await uploadSelectedFiles();
});

loadFiles();