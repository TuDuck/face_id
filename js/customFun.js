$(document).ready(function () {
    var currentPage = window.location.pathname.split("/").pop(); // VD: index.html
  
    $(".navbar__list li").each(function () {
        var anchor = $(this).find("a");
        var href = anchor.attr("href");
  
        if (href === currentPage) {
            $(".navbar__list li").removeClass("active"); // clear toàn bộ
            $(this).addClass("active"); // thêm active đúng mục
        }
    });
  });
//// ngăn default Event login
document.getElementById('login-form').addEventListener('submit', function(event) {
    event.preventDefault(); // Ngăn chặn gửi form mặc định
    auth.login(); // Gọi hàm xử lý đăng nhập
});

// show password
document.addEventListener('DOMContentLoaded', () => {
    const toggle = document.getElementById("togglePassword");
    const password = document.getElementById("login-password");

    if (!toggle || !password) return;

    toggle.addEventListener("click", () => {
        const isHidden = password.type === "password";
        password.type = isHidden ? "text" : "password";
        toggle.classList.toggle("fa-eye", !isHidden);
        toggle.classList.toggle("fa-eye-slash", isHidden);
    });
});




/// student
  function showStuAddForm() {
    document.getElementById("addStudentForm").classList.add("show");
}

function closeStuAddForm() {
    document.getElementById("addStudentForm").classList.remove("show");
    window.location.reload(); // Reload trang
}

function showStuUpdateForm() {
    document.getElementById("updateStudentForm").classList.add("show");
}

function closeStuUpdateForm() {
    document.getElementById("updateStudentForm").classList.remove("show");
    window.location.reload(); // Reload trang
}

// teacher
function showTeaAddForm() {
    document.getElementById("addTeacherForm").classList.add("show");
}

function closeTeaAddForm() {
    document.getElementById("addTeacherForm").classList.remove("show");
    window.location.reload(); // Reload trang
}

function showTeaUpdateForm() {
    document.getElementById("updateTeacherForm").classList.add("show");
}

function closeTeaUpdateForm() {
    document.getElementById("updateTeacherForm").classList.remove("show");
    window.location.reload(); // Reload trang
}

/// classs
function showClaAddForm() {
    document.getElementById("addClassForm").classList.add("show");
}

function closeClaAddForm() {
    document.getElementById("addClassForm").classList.remove("show");
    window.location.reload(); // Reload trang
}

function showClaUpdateForm() {
    document.getElementById("updateClassForm").classList.add("show");
}

function closeClaUpdateForm() {
    document.getElementById("updateClassForm").classList.remove("show");
    window.location.reload(); // Reload trang
}

/// classs teacher
function showClaTeaUpdateForm() {
    document.getElementById("updateClassTeacherForm").classList.add("show");
    console.log("mở form update 2")
}

function closeClaTeaUpdateForm() {
    document.getElementById("updateClassTeacherForm").classList.remove("show");
    window.location.reload(); // Reload trang
}

/// course
function showCouAddForm() {
    document.getElementById("addCourseForm").classList.add("show");
}

function closeCouAddForm() {
    document.getElementById("addCourseForm").classList.remove("show");
    window.location.reload(); // Reload trang
}

function showCouUpdateForm() {
    document.getElementById("updateCourseForm").classList.add("show");
}

function closeCouUpdateForm() {
    document.getElementById("updateCourseForm").classList.remove("show");
    window.location.reload(); // Reload trang
}

/// course teacher
function showCouTeaUpdateForm() {
    document.getElementById("updateCourseTeacherForm").classList.add("show");
    console.log("mở form update 2")
}

function closeCouTeaUpdateForm() {
    document.getElementById("updateCourseTeacherForm").classList.remove("show");
    window.location.reload(); // Reload trang
}

//// schedule
function showSchAddForm() {
    document.getElementById("addScheduleForm").classList.add("show");
}

function closeSchAddForm() {
    document.getElementById("addScheduleForm").classList.remove("show");
    window.location.reload(); // Reload trang
}

function showSchUpdateForm() {
    document.getElementById("updateScheduleForm").classList.add("show");
}

function closeSchUpdateForm() {
    document.getElementById("updateScheduleForm").classList.remove("show");
    window.location.reload(); // Reload trang
}

// attendance
function showExAddForm() {
    document.getElementById("excelForm").classList.add("show");
}

function closeExAddForm() {
    document.getElementById("excelForm").classList.remove("show");
    window.location.reload(); // Reload trang
}

function fileToBase64(file, callback) {
    const reader = new FileReader();
    reader.onload = () => callback(reader.result.split(',')[1]); // Chỉ lấy phần base64
    reader.onerror = () => callback(null);
    reader.readAsDataURL(file);
}


  