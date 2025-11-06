chrome.runtime.onMessage.addListener(function(request, sender, sendResponse) {
    if (request.action === "analyze_text") {
        fetch("http://127.0.0.1:5000/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ text: request.text })
        })
        .then(response => response.json())
        .then(data => sendResponse({ is_offensive: data.offensive }))
        .catch(error => console.error("Error:", error));
        return true;
    }
});
