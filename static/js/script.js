document.addEventListener('DOMContentLoaded', function() {
    // Single text analysis form
    const singleForm = document.getElementById('singleAnalysisForm');
    const singleResult = document.getElementById('singleResult');
    const sentimentAlert = document.getElementById('sentimentAlert');
    const sentimentText = document.getElementById('sentimentText');

    singleForm.addEventListener('submit', async function(e) {
        e.preventDefault();
        
        const text = document.getElementById('feedbackText').value.trim();
        if (!text) {
            alert('Please enter some text to analyze.');
            return;
        }

        try {
            const response = await fetch('/analyze', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/x-www-form-urlencoded',
                },
                body: `text=${encodeURIComponent(text)}`
            });

            const data = await response.json();

            if (response.ok) {
                // Update UI with results
                sentimentText.textContent = data.sentiment_label;
                
                // Set alert style based on sentiment
                sentimentAlert.className = 'alert';
                if (data.sentiment === 1) {
                    sentimentAlert.classList.add('sentiment-positive');
                } else if (data.sentiment === -1) {
                    sentimentAlert.classList.add('sentiment-negative');
                } else {
                    sentimentAlert.classList.add('sentiment-neutral');
                }

                singleResult.style.display = 'block';
            } else {
                alert('Error: ' + data.error);
            }
        } catch (error) {
            alert('Error analyzing text: ' + error.message);
        }
    });

    // File upload form enhancement
    const fileInput = document.getElementById('feedbackFile');
    fileInput.addEventListener('change', function() {
        if (this.files.length > 0) {
            const fileName = this.files[0].name;
            const fileSize = (this.files[0].size / 1024 / 1024).toFixed(2); // MB
            console.log(`Selected file: ${fileName} (${fileSize} MB)`);
        }
    });
});