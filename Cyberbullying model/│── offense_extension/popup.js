document.getElementById('analyzeButton').addEventListener('click', function () {
    let commentText = document.getElementById('commentText').value;
  
    // Send the comment to the background for analysis
    chrome.runtime.sendMessage({ action: "checkOffensive", text: commentText });
  });
  