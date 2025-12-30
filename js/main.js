// FinAI Academy - Main JavaScript

document.addEventListener('DOMContentLoaded', function() {
    // Progress tracking
    initProgressTracking();

    // Smooth scroll for navigation
    initSmoothScroll();

    // Day card animations
    initCardAnimations();

    // Module completion tracking
    initModuleTracking();
});

// Progress Tracking
function initProgressTracking() {
    const progressFill = document.getElementById('progressFill');
    const progressText = document.getElementById('progress');

    if (!progressFill || !progressText) return;

    // Get completed modules from localStorage
    const completed = getCompletedModules();
    const totalModules = 24; // 6 days × 4 sessions
    const percentage = Math.round((completed.length / totalModules) * 100);

    progressFill.style.width = percentage + '%';
    progressText.textContent = percentage + '%';
}

function getCompletedModules() {
    const stored = localStorage.getItem('finai_completed');
    return stored ? JSON.parse(stored) : [];
}

function markModuleComplete(moduleId) {
    const completed = getCompletedModules();
    if (!completed.includes(moduleId)) {
        completed.push(moduleId);
        localStorage.setItem('finai_completed', JSON.stringify(completed));
        initProgressTracking();
    }
}

function isModuleComplete(moduleId) {
    return getCompletedModules().includes(moduleId);
}

// Smooth Scrolling
function initSmoothScroll() {
    document.querySelectorAll('a[href^="#"]').forEach(anchor => {
        anchor.addEventListener('click', function(e) {
            e.preventDefault();
            const target = document.querySelector(this.getAttribute('href'));
            if (target) {
                target.scrollIntoView({
                    behavior: 'smooth',
                    block: 'start'
                });
            }
        });
    });
}

// Card Animations
function initCardAnimations() {
    const observer = new IntersectionObserver((entries) => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                entry.target.classList.add('visible');
            }
        });
    }, {
        threshold: 0.1
    });

    document.querySelectorAll('.day-card, .objective-card, .tool-card, .usecase-card').forEach(card => {
        card.style.opacity = '0';
        card.style.transform = 'translateY(20px)';
        card.style.transition = 'opacity 0.5s ease, transform 0.5s ease';
        observer.observe(card);
    });
}

// Add visible class styles
const style = document.createElement('style');
style.textContent = `
    .visible {
        opacity: 1 !important;
        transform: translateY(0) !important;
    }
`;
document.head.appendChild(style);

// Module Tracking
function initModuleTracking() {
    // Add completion buttons to module pages
    const completeBtn = document.querySelector('.complete-module-btn');
    if (completeBtn) {
        const moduleId = completeBtn.dataset.moduleId;

        if (isModuleComplete(moduleId)) {
            completeBtn.textContent = '✓ Abgeschlossen';
            completeBtn.classList.add('completed');
        }

        completeBtn.addEventListener('click', function() {
            markModuleComplete(moduleId);
            this.textContent = '✓ Abgeschlossen';
            this.classList.add('completed');
        });
    }
}

// Utility: Format code blocks
function formatCodeBlocks() {
    document.querySelectorAll('pre code').forEach(block => {
        // Add line numbers
        const lines = block.textContent.split('\n');
        const numbered = lines.map((line, i) =>
            `<span class="line-number">${i + 1}</span>${line}`
        ).join('\n');
        block.innerHTML = numbered;
    });
}

// Copy code functionality
function copyCode(button) {
    const codeBlock = button.closest('.code-block');
    const code = codeBlock.querySelector('code').textContent;

    navigator.clipboard.writeText(code).then(() => {
        const originalText = button.textContent;
        button.textContent = 'Kopiert!';
        setTimeout(() => {
            button.textContent = originalText;
        }, 2000);
    });
}

// Quiz functionality for exercises
function checkQuizAnswer(questionId, correctAnswer) {
    const selected = document.querySelector(`input[name="${questionId}"]:checked`);
    const feedback = document.getElementById(`${questionId}-feedback`);

    if (!selected) {
        feedback.textContent = 'Bitte wählen Sie eine Antwort.';
        feedback.className = 'feedback warning';
        return;
    }

    if (selected.value === correctAnswer) {
        feedback.textContent = 'Richtig! Gut gemacht.';
        feedback.className = 'feedback success';
    } else {
        feedback.textContent = 'Leider falsch. Versuchen Sie es noch einmal.';
        feedback.className = 'feedback error';
    }
}

// Search functionality
function initSearch() {
    const searchInput = document.getElementById('search-input');
    if (!searchInput) return;

    searchInput.addEventListener('input', function() {
        const query = this.value.toLowerCase();
        document.querySelectorAll('.searchable').forEach(item => {
            const text = item.textContent.toLowerCase();
            item.style.display = text.includes(query) ? '' : 'none';
        });
    });
}

// Dark mode toggle (optional)
function toggleDarkMode() {
    document.body.classList.toggle('dark-mode');
    const isDark = document.body.classList.contains('dark-mode');
    localStorage.setItem('finai_darkmode', isDark);
}

// Load dark mode preference
function loadDarkModePreference() {
    const isDark = localStorage.getItem('finai_darkmode') === 'true';
    if (isDark) {
        document.body.classList.add('dark-mode');
    }
}

// Initialize on load
loadDarkModePreference();
