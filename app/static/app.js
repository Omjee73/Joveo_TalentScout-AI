// TalentScout AI - Frontend Application Logic
// Handles interaction between UI and REST API

document.addEventListener('DOMContentLoaded', function() {
    // Handle example button clicks
    const exampleBtns = document.querySelectorAll('.example-btn');
    
    exampleBtns.forEach(btn => {
        btn.addEventListener('click', function() {
            const requestText = this.getAttribute('data-example');
            const textarea = document.getElementById('hiringRequest');
            textarea.value = requestText;
        });
    });
    
    // Handle form submission
    const form = document.getElementById('hiringRequestForm');
    if (form) {
        form.addEventListener('submit', function(e) {
            e.preventDefault();
            
            const requestText = document.getElementById('hiringRequest').value.trim();
            if (!requestText) {
                alert('Please enter a hiring request.');
                return;
            }
            
            // Submit to API
            fetch('/api/runs', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({ request: requestText })
            })
            .then(response => response.json())
            .then(data => {
                if (data.run_id && data.status === 'awaiting_clarification') {
                    window.location.href = '/clarify?run_id=' + data.run_id;
                } else if (data.run_id && data.status === 'search_plan_pending') {
                    window.location.href = '/search-plan?run_id=' + data.run_id;
                } else if (data.run_id) {
                    window.location.href = '/results?run_id=' + data.run_id;
                } else {
                    alert('Error starting analysis: ' + (data.error || 'Unknown error'));
                }
            })
            .catch(error => {
                console.error('Error:', error);
                alert('Failed to start analysis. Please try again.');
            });
        });
    }
});