const studentConfig = {
    inputMap: {
        studentId: 'studentId',
        fullName: 'fullName',
        classId: 'classId',
        imageBase64: 'imageBase64'
    },
    inputMapUp: {
        studentId: 'upstudentId',
        fullName: 'upfullName',
        classId: 'upclassId',
        imageBase64: 'upimageBase64'
    },
    formId: 'addStudentForm',
    formId2: 'updateStudentForm',
    keyField: 'studentId',
    api: {
        get: 'http://localhost:8080/api/student/getStudent',
        find: 'http://localhost:8080/api/student/findByStudentId?studentId=',
        insert: 'http://localhost:8080/api/student/create',
        update: 'http://localhost:8080/api/student/update',
        delete: 'http://localhost:8080/api/student'

    }
};

$(document).ready(function () {
    loadStudentTable();
});


function loadStudentTable() {
    crud.loadTable({
        apiUrl: studentConfig.api.get,
        tableSelector: '.data-table-student',
        columns: ['studentId', 'fullName', 'classId'],
        keyField: studentConfig.keyField,
        config: {
            editHandler: editStudent,
            deleteHandler: deleteStudent
        }
    });
}

function editStudent(id) {
    crud.edit({
        apiFindUrl: studentConfig.api.find,
        id,
        inputMap: studentConfig.inputMapUp,
        keyField: studentConfig.keyField,
        formId: studentConfig.formId2,
        saveHandler: saveStudent
    });
}


function saveStudent() {
    // Xác định hành động dựa trên trạng thái hoặc API
    const isUpdate = document.getElementById(studentConfig.formId2).classList.contains("show");
    
    // Chọn formId dựa trên hành động
    const formId = isUpdate ? studentConfig.formId2 : studentConfig.formId;
    const inputMap = isUpdate ? studentConfig.inputMapUp : studentConfig.inputMap;
    crud.save({
        insertUrl: studentConfig.api.insert,
        updateUrl: studentConfig.api.update,
        inputMap: inputMap,
        keyField: studentConfig.keyField,
        formId: formId, // Dùng formId động
        reload: loadStudentTable
    });
}

function deleteStudent(id) {
    crud.delete({
        apiDeleteUrl: studentConfig.api.delete,
        keyField: studentConfig.keyField,
        id,
        reload: loadStudentTable
    });
}
