
document.addEventListener("DOMContentLoaded", function () {

    const mriInput = document.getElementById("mriInput");
    const browseBtn = document.getElementById("browseBtn");
    const uploadArea = document.getElementById("uploadArea");
    const previewSection = document.getElementById("previewSection");
    const imagePreview = document.getElementById("imagePreview");
    const fileName = document.getElementById("fileName");
    const predictBtn = document.getElementById("predictBtn");
    const resetBtn = document.getElementById("resetBtn");
    const uploadForm = document.getElementById("uploadForm");

    if (!mriInput || !browseBtn || !uploadArea || !uploadForm) {
        console.error("Some required HTML elements were not found.");
        return;
    }

    // Open file browser
    browseBtn.addEventListener("click", function (event) {
        event.stopPropagation();
        mriInput.click();
    });

    // Allow clicking the upload area
    uploadArea.addEventListener("click", function (event) {
        if (event.target.closest("button")) return;
        mriInput.click();
    });

    // Validate and display selected image
    function handleFile(file) {

        if (!file) return;

        const allowedTypes = [
            "image/jpeg",
            "image/png",
            "image/webp"
        ];

        if (!allowedTypes.includes(file.type)) {
            alert("Please upload a JPG, JPEG, PNG or WEBP image.");
            mriInput.value = "";
            return;
        }

        if (file.size > 10 * 1024 * 1024) {
            alert("File size must be less than 10 MB.");
            mriInput.value = "";
            return;
        }

        const reader = new FileReader();

        reader.onload = function (event) {

            if (imagePreview) {
                imagePreview.src = event.target.result;
            }

            if (fileName) {
                fileName.textContent = file.name;
            }

            if (previewSection) {
                previewSection.style.display = "block";
            }
        };

        reader.readAsDataURL(file);
    }

    // Handle file selection
    mriInput.addEventListener("change", function () {
        handleFile(this.files[0]);
    });

    // Drag over upload area
    uploadArea.addEventListener("dragover", function (event) {
        event.preventDefault();
        uploadArea.classList.add("dragover");
    });

    // Remove drag highlight
    uploadArea.addEventListener("dragleave", function (event) {
        event.preventDefault();
        uploadArea.classList.remove("dragover");
    });

    // Handle dropped image
    uploadArea.addEventListener("drop", function (event) {
        event.preventDefault();
        uploadArea.classList.remove("dragover");

        const files = event.dataTransfer.files;

        if (files.length > 0) {
            const file = files[0];

            try {
                const transfer = new DataTransfer();
                transfer.items.add(file);
                mriInput.files = transfer.files;
            } catch (error) {
                console.error("Could not attach dropped file:", error);
                alert("Please use Browse Files to select your image.");
                return;
            }

            handleFile(file);
        }
    });

    // Reset upload section
    if (resetBtn) {
        resetBtn.addEventListener("click", function () {
            uploadForm.reset();

            if (previewSection) {
                previewSection.style.display = "none";
            }

            if (imagePreview) {
                imagePreview.src = "";
            }

            if (fileName) {
                fileName.textContent = "";
            }

            if (predictBtn) {
                predictBtn.disabled = false;
                predictBtn.textContent = "Predict Tumour";
            }
        });
    }

    // Show loading state during prediction
    uploadForm.addEventListener("submit", function (event) {

        if (!mriInput.files || mriInput.files.length === 0) {
            event.preventDefault();
            alert("Please select an MRI image first.");
            return;
        }

        if (predictBtn) {
            predictBtn.disabled = true;
            predictBtn.textContent = "Analysing MRI Image...";
        }
    });

});
