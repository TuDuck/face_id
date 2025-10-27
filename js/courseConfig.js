const courseConfig = {
    inputMap: {
        courseId:'courseId',
        courseName: 'courseName',
        classId: 'classId',       
        teacherId: 'teacherId'
    },
    inputMapUp: {
        courseId:'upcourseId',
        courseName: 'upcourseName',
    },
    inputMapUp2: {
        courseId: 'upcourseId2',
        courseName: 'upcourseName2',
        teacherId: 'upteacherId2',
        classId: 'upclassId2'
    },
    formId: 'addCourseForm',
    formId2: 'updateCourseForm',
    formId3: 'updateCourseTeacherForm',
    keyField: 'courseId',
    keyField2:'courseName',
    keyField3: 'classId',
    keyFields: ['courseId', 'teacherId','classId'],
    api: {
        insert: 'http://localhost:8080/api/course',

        getCourseName: 'http://localhost:8080/api/course/distinct',
        updateCourseName: 'http://localhost:8080/api/course/updateCourseName',
        deleteCourseName: 'http://localhost:8080/api/course/deleteAllById',
        findById: 'http://localhost:8080/api/course/findById?courseId=',

        getCourseTecherId: 'http://localhost:8080/api/course/getAllId',
        updateBy2Id:'http://localhost:8080/api/course/update',
        deleteBy2Id: 'http://localhost:8080/api/course/deleteBy2Id',
        findByCourseTeacherNull: 'http://localhost:8080/api/course/findByIdNull?courseId=',
        findByCourseIdAndTeacherId:'http://localhost:8080/api/course/findByCourseIdAndClassId'
    }
};

$(document).ready(function () {
    loadCourseTable();
    loadCourseIsTeacherTable();
});

function loadCourseTable() {
    crud.loadTable({
        apiUrl: courseConfig.api.getCourseName,
        tableSelector: '.data-table-course',
        columns: ['courseId', 'courseName'],
        keyField: courseConfig.keyField,
        config: {
            editHandler: editCourse,
            deleteHandler: deleteCourseName
        }
    });
}

function loadCourseIsTeacherTable() {
    crud.loadTable({
        apiUrl: courseConfig.api.getCourseTecherId,
        tableSelector: '.data-table-courseIsClass',
        columns: ['courseId', 'courseName', 'teacherId','classId'],
        keyField: courseConfig.keyField,
        config: {
            editHandler: editCourseTeacher,
            deleteHandler: deleteCourseTeacher,
            keyFields: courseConfig.keyFields
        }
    });
}

function editCourse(id) {
    crud.edit({
        apiFindUrl: courseConfig.api.findById,
        id,
        inputMap: courseConfig.inputMapUp,
        keyField: courseConfig.keyField,
        formId: courseConfig.formId2,
        saveHandler: saveCourse
    });
}

// Sửa class + teacher (dựa vào  courseId +classId + teacherId)
function editCourseTeacher(record) {
    document.getElementById("oldTeacherId").value = record.teacherId;
    document.getElementById("oldClassId").value = record.classId;
    const fullUrl = `${courseConfig.api.findByCourseIdAndTeacherId}?courseId=${encodeURIComponent(record.courseId)}&teacherId=${encodeURIComponent(record.teacherId)}&classId=${encodeURIComponent(record.classId)}`;
    console.log(fullUrl);
    crud.editCustom({
        apiFindUrl: fullUrl,
        inputMap: courseConfig.inputMapUp2,
        keyFields: courseConfig.keyFields,
        formId: courseConfig.formId3,
        saveHandler: saveCourseTeacher
    });
}




function saveCourse() {
    // Xác định hành động dựa trên trạng thái hoặc API
    const isUpdate = document.getElementById(courseConfig.formId2).classList.contains("show");
    
    // Chọn formId dựa trên hành động
    const formIds = isUpdate ? courseConfig.formId2 : courseConfig.formId;
    const inputMaps = isUpdate ? courseConfig.inputMapUp : courseConfig.inputMap;
    crud.save({
        insertUrl: courseConfig.api.insert,
        updateUrl: courseConfig.api.updateCourseName,
        inputMap: inputMaps,
        keyField: courseConfig.keyField,
        formId: formIds, // Dùng formId động
        reload: loadCourseTable
    });
}

// Lưu cập nhật class + teacher (dựa vào classId và teacherId cũ)
function saveCourseTeacher() {
    crud.updateCustom({
        updateUrl: courseConfig.api.updateBy2Id,
        inputMap: courseConfig.inputMapUp2,
        keyFields: courseConfig.keyFields, // Truyền mảng keyFields
        formId: courseConfig.formId3,
        reload: loadCourseIsTeacherTable
    });
}


function deleteCourseName(id) {
    crud.delete({
        apiDeleteUrl: courseConfig.api.deleteCourseName,
        keyField: courseConfig.keyField,
        id,
        reload: loadCourseTable
    });
}

function deleteCourseTeacher(record) {
    const id = {
        courseId: record.courseId,
        classId: record.classId
    };
    crud.deleteCustom({
        apiDeleteUrl: courseConfig.api.deleteBy2Id,
        keyFields: courseConfig.keyFields,
        id: id,
        reload: loadCourseIsTeacherTable
    });
}
