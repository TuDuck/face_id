const teacherConfig = {
    inputMap: {
        teacherId: 'teacherId',
        fullName: 'fullName',
        password: 'password'
    },
    inputMapup: {
        teacherId: 'upteacherId',
        fullName: 'upfullName',
        password: 'uppassword'
    },
    formId: 'addTeacherForm',
    formId2: 'updateTeacherForm',
    keyField: 'teacherId',
    api: {
        get: 'http://localhost:8080/auth/getTeacher',
        find: 'http://localhost:8080/auth/findByTeacherId?teacherId=',
        insert: 'http://localhost:8080/auth/registry',
        update: 'http://localhost:8080/auth/update',
        delete: 'http://localhost:8080/auth'

    }
};

$(document).ready(function () {
    loadTeacherTable();
});


function loadTeacherTable() {
    crud.loadTable({
        apiUrl: teacherConfig.api.get,
        tableSelector: '.data-table-teacher',
        columns: ['teacherId', 'fullName'],
        keyField: teacherConfig.keyField,
        config: {
            editHandler: editTeacher,
            deleteHandler: deleteTeacher
        }
    });
}

function editTeacher(id) {
    crud.edit({
        apiFindUrl: teacherConfig.api.find,
        id,
        inputMap: teacherConfig.inputMapup,
        keyField: teacherConfig.keyField,
        formId: teacherConfig.formId2,
        saveHandler: saveTeacher
    });
}

function saveTeacher() {

     // Xác định hành động dựa trên trạng thái hoặc API
     const isUpdate = document.getElementById(teacherConfig.formId2).classList.contains("show");
    
     // Chọn formId dựa trên hành động
     const formId = isUpdate ? teacherConfig.formId2 : teacherConfig.formId;
     const inputMap = isUpdate ? teacherConfig.inputMapup : teacherConfig.inputMap;
     

    crud.save({
        insertUrl: teacherConfig.api.insert,
        updateUrl: teacherConfig.api.update,
        inputMap: inputMap,
        keyField: teacherConfig.keyField,
        formId: formId,
        reload: loadTeacherTable
    });
}

function deleteTeacher(id) {
    crud.delete({
        apiDeleteUrl: teacherConfig.api.delete,
        keyField: teacherConfig.keyField,
        id,
        reload: loadTeacherTable
    });
}
