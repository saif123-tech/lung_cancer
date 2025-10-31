// JavaScript for Lung Cancer Risk Assessment
document.addEventListener('DOMContentLoaded', function() {
    const form = document.getElementById('predictionForm');
    const resultContainer = document.getElementById('result');
    const predictionResult = document.getElementById('predictionResult');
    const errorContainer = document.getElementById('error');
    const errorMessage = document.getElementById('errorMessage');

    form.addEventListener('submit', async function(e) {
        e.preventDefault();
        
        // Show loading state
        const submitBtn = form.querySelector('.submit-btn');
        const originalText = submitBtn.textContent;
        submitBtn.innerHTML = '<span class="loading"></span> Processing...';
        submitBtn.disabled = true;
        
        // Hide previous results
        resultContainer.style.display = 'none';
        errorContainer.style.display = 'none';
        
        try {
            // Collect form data
            const formData = new FormData(form);
            const data = {};
            
            // Convert form data to object
            for (let [key, value] of formData.entries()) {
                // Convert numeric values
                if (key === 'AGE') {
                    data[key] = parseInt(value);
                } else {
                    data[key] = parseInt(value) || value;
                }
            }
            
            // Make prediction request
            const response = await fetch('/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify(data)
            });
            
            const result = await response.json();
            
            if (result.error) {
                throw new Error(result.error);
            }
            
            // Display results in the modal
            displayResults(result);
            
        } catch (error) {
            showError(error.message);
        } finally {
            // Restore button state
            submitBtn.textContent = originalText;
            submitBtn.disabled = false;
        }
    });

    function displayResults(result) {
        const riskClass = result.prediction === 1 ? 'risk-high' : 'risk-low';
        const riskText = result.prediction_label;
        const confidence = (result.confidence * 100).toFixed(1);
        
        const html = `
            <div class="risk-assessment">
                <h3 class="${riskClass}">Risk Level: ${riskText}</h3>
                
                <div class="probability-bar">
                    <div class="probability-fill" style="width: ${confidence}%"></div>
                </div>
                <div class="probability-text">
                    Confidence: ${confidence}%
                </div>
                
                <div class="probabilities">
                    <p><strong>Probability of High Risk:</strong> ${(result.probability_high_risk * 100).toFixed(1)}%</p>
                    <p><strong>Probability of Low Risk:</strong> ${(result.probability_low_risk * 100).toFixed(1)}%</p>
                </div>
                
                <div class="feature-list">
                    <h3>Features Used:</h3>
                    <ul>
                        ${Object.entries(result.features_used)
                            .map(([key, value]) => `<li><strong>${formatFeatureName(key)}:</strong> ${formatFeatureValue(key, value)}</li>`)
                            .join('')}
                    </ul>
                </div>
                
                ${result.health_recommendations && result.health_recommendations.length > 0 ? `
                <div class="health-recommendations">
                    <h3><i class="fas fa-heartbeat"></i> Health Recommendations:</h3>
                    <ul>
                        ${result.health_recommendations.map(rec => `<li><i class="fas fa-check-circle"></i> ${rec}</li>`).join('')}
                    </ul>
                </div>
                ` : ''}
                
                ${result.key_factors && result.key_factors.length > 0 ? `
                <div class="key-factors">
                    <h3><i class="fas fa-exclamation-triangle"></i> Key Factors:</h3>
                    <ul>
                        ${result.key_factors.map(factor => `<li><i class="fas fa-info-circle"></i> ${factor}</li>`).join('')}
                    </ul>
                </div>
                ` : ''}
                
                <div class="disclaimer">
                    <p><strong>Disclaimer:</strong> This is a predictive model based on machine learning. 
                    It is not a substitute for professional medical advice. Please consult a healthcare 
                    professional for proper diagnosis and treatment.</p>
                </div>
            </div>
        `;
        
        predictionResult.innerHTML = html;
        resultContainer.style.display = 'block';
        
        // Scroll to results
        resultContainer.scrollIntoView({ behavior: 'smooth' });
    }

    function showError(message) {
        errorMessage.textContent = message;
        errorContainer.style.display = 'block';
        errorContainer.scrollIntoView({ behavior: 'smooth' });
    }

    function formatFeatureName(name) {
        // Convert snake_case to Title Case with spaces
        return name
            .split('_')
            .map(word => word.charAt(0).toUpperCase() + word.slice(1).toLowerCase())
            .join(' ');
    }

    function formatFeatureValue(name, value) {
        // Special formatting for specific features
        if (name === 'GENDER') {
            return value === 0 ? 'Male' : 'Female';
        }
        else if (name === 'AGE') {
            return Math.round(value); // Age should be integer
        }
        else if (['SMOKING', 'ALCOHOL CONSUMING', 'YELLOW_FINGERS', 'ANXIETY', 
                 'PEER_PRESSURE', 'CHRONIC DISEASE', 'FATIGUE', 'ALLERGY', 
                 'WHEEZING', 'COUGHING', 'SHORTNESS OF BREATH', 
                 'SWALLOWING DIFFICULTY', 'CHEST PAIN'].includes(name)) {
            return value === 1 ? 'No/Mild' : 'Yes/Severe';
        }
        
        return value.toFixed(2);
    }

    // Add input validation
    const numberInputs = form.querySelectorAll('input[type="number"]');
    numberInputs.forEach(input => {
        input.addEventListener('input', function() {
            if (this.validity.rangeOverflow) {
                this.setCustomValidity('Value is too high');
            } else if (this.validity.rangeUnderflow) {
                this.setCustomValidity('Value is too low');
            } else {
                this.setCustomValidity('');
            }
        });
    });

    // Add form reset functionality
    const resetBtn = document.createElement('button');
    resetBtn.type = 'button';
    resetBtn.textContent = 'Reset Form';
    resetBtn.className = 'reset-btn';
    resetBtn.style.cssText = `
        width: 100%;
        padding: 10px;
        background: #6c757d;
        color: white;
        border: none;
        border-radius: 6px;
        margin-top: 10px;
        cursor: pointer;
    `;
    resetBtn.addEventListener('click', function() {
        form.reset();
        resultContainer.style.display = 'none';
        errorContainer.style.display = 'none';
    });
    
    form.appendChild(resetBtn);
});
