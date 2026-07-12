/**
 * OptiCrop: Smart Agricultural Production Optimization Engine
 * Client-Side JavaScript Module
 * ------------------------------------------------------------
 * Handles HTML5 form validation, submit button disabling, loading spinner,
 * smooth anchor page scrolling, and duplicate submission prevention.
 */

document.addEventListener("DOMContentLoaded", function () {
    
    // 1. Form Validation and Loading State Implementation
    const predictionForm = document.getElementById("predictionForm");
    const submitBtn = document.getElementById("submitBtn");
    
    if (predictionForm && submitBtn) {
        predictionForm.addEventListener("submit", function (event) {
            
            // Check HTML5 validity
            if (!predictionForm.checkValidity()) {
                event.preventDefault();
                event.stopPropagation();
                predictionForm.classList.add("was-validated");
                return;
            }
            
            // Valid Form - Prevent Duplicate Submissions and Show Loading State
            // We store the original button contents
            const originalHTML = submitBtn.innerHTML;
            
            // Disable the button to block double clicks
            submitBtn.disabled = true;
            
            // Show spinning animation and loading text
            submitBtn.innerHTML = `
                <span class="spinner-border spinner-border-sm me-2" role="status" aria-hidden="true"></span>
                Analyzing Soil and Environmental Conditions...
            `;
            
            // Note: Since we are using standard POST form submission, the page will reload
            // once Flask returns the response. If we permanently disable the button, 
            // the form submit process might get cancelled in some browsers, so we submit programmatically.
            // But to be completely safe, we let the form submit cycle complete naturally by not calling preventDefault.
            // On page load, the button state will reset automatically.
        });
    }

    // 2. Smooth Scrolling for Page Anchors (Home, How it Works, Model Stats)
    const anchorLinks = document.querySelectorAll('a[href^="/#"], a[href^="#"]');
    
    anchorLinks.forEach(anchor => {
        anchor.addEventListener("click", function (e) {
            const hrefAttr = this.getAttribute("href");
            const targetId = hrefAttr.includes("#") ? hrefAttr.substring(hrefAttr.indexOf("#")) : null;
            
            if (targetId && targetId !== "#") {
                const targetElement = document.querySelector(targetId);
                
                if (targetElement) {
                    e.preventDefault();
                    
                    // Collapse navbar if on mobile
                    const navbarCollapse = document.getElementById("optiCropNavbar");
                    if (navbarCollapse && navbarCollapse.classList.contains("show")) {
                        const bsCollapse = bootstrap.Collapse.getInstance(navbarCollapse);
                        if (bsCollapse) {
                            bsCollapse.hide();
                        }
                    }
                    
                    // Smooth scroll to element
                    targetElement.scrollIntoView({
                        behavior: "smooth",
                        block: "start"
                    });
                    
                    // Update URL hash without jumping page
                    history.pushState(null, null, targetId);
                }
            }
        });
    });

    // 3. Highlight Active Navigation Item Based on Route
    const currentPath = window.location.pathname;
    const navLinks = document.querySelectorAll(".navbar-nav .nav-link");
    
    navLinks.forEach(link => {
        const linkPath = link.getAttribute("href");
        if (linkPath === currentPath) {
            link.classList.add("active");
            link.setAttribute("aria-current", "page");
        } else {
            link.classList.remove("active");
            link.removeAttribute("aria-current");
        }
    });
});
