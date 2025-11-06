document.addEventListener("input", function(event) {
    if (event.target.tagName === "TEXTAREA" || event.target.tagName === "INPUT") {
        chrome.runtime.sendMessage({ action: "analyze_text", text: event.target.value }, function(response) {
            if (response.is_offensive) {
                alert("⚠️ Warning: This comment might be offensive!");
            }
        });
    }
});
