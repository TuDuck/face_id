const classConfig = {
    inputMap: {
        classId: 'classId',
        className: 'className',
        teacherId: 'teacherId'
    },
    inputMapUp: {
        classId: 'upclassId',
        className: 'upclassName',
    },
    inputMapUp2: {
        classId: 'upclassId2',
        className: 'upclassName2',
        teacherId: 'upteacherId2'
    },
    formId: 'addClassForm',
    formId2: 'updateClassForm',
    formId3: 'updateClassTeacherForm',
    keyField: 'classId',
    keyField2:'className',
    keyField3: 'teacherId',
    keyFields: ['classId', 'teacherId'],
    api: {
        insert: 'http://localhost:8080/api/class',

        getClassName: 'http://localhost:8080/api/class/distinct',
        updateClassName: 'http://localhost:8080/api/class/updateClassName',
        deleteClassName: 'http://localhost:8080/api/class/deleteAllById',
        findById: 'http://localhost:8080/api/class/findById?classId=',

        getClassTecherId: 'http://localhost:8080/api/class/getAllId',
        updateBy2Id:'http://localhost:8080/api/class/update',
        deleteBy2Id: 'http://localhost:8080/api/class/deleteBy2Id',
        findByClassTeacherNull: 'http://localhost:8080/api/class/findByTeacherIdNull?classId=',
        findByClassIdAndTeacherId:'http://localhost:8080/api/class/findByClassIdAndTeacherId'
    }
};

$(document).ready(function () {
    loadClassTable();
    loadClassIsTeacherTable();
});

function loadClassTable() {
    crud.loadTable({
        apiUrl: classConfig.api.getClassName,
        tableSelector: '.data-table-class',
        columns: ['classId', 'className'],
        keyField: classConfig.keyField,
        config: {
            editHandler: editClass,
            deleteHandler: deleteClassName
        }
    });
}

function loadClassIsTeacherTable() {
    crud.loadTable({
        apiUrl: classConfig.api.getClassTecherId,
        tableSelector: '.data-table-classIsTeacher',
        columns: ['classId', 'className', 'teacherId'],
        keyField: classConfig.keyField,
        config: {
            editHandler: editClassTeacher,
            deleteHandler: deleteClassTeacher,
            keyFields: classConfig.keyFields
        }
    });
}

function editClass(id) {
    crud.edit({
        apiFindUrl: classConfig.api.findById,
        id,
        inputMap: classConfig.inputMapUp,
        keyField: classConfig.keyField,
        formId: classConfig.formId2,
        saveHandler: saveClass
    });
}

// Sửa class + teacher (dựa vào classId + teacherId)
function editClassTeacher(record) {
    document.getElementById("oldTeacherId").value = record.teacherId;
    const fullUrl = `${classConfig.api.findByClassIdAndTeacherId}?classId=${encodeURIComponent(record.classId)}&teacherId=${encodeURIComponent(record.teacherId)}`;
    crud.editCustom({
        apiFindUrl: fullUrl,
        inputMap: classConfig.inputMapUp2,
        keyFields: classConfig.keyFields,
        formId: classConfig.formId3,
        saveHandler: saveClassTeacher
    });
}




function saveClass() {
    // Xác định hành động dựa trên trạng thái hoặc API
    const isUpdate = document.getElementById(classConfig.formId2).classList.contains("show");
    
    // Chọn formId dựa trên hành động
    const formIds = isUpdate ? classConfig.formId2 : classConfig.formId;
    const inputMaps = isUpdate ? classConfig.inputMapUp : classConfig.inputMap;
    crud.save({
        insertUrl: classConfig.api.insert,
        updateUrl: classConfig.api.updateClassName,
        inputMap: inputMaps,
        keyField: classConfig.keyField,
        formId: formIds, // Dùng formId động
        reload: loadClassTable
    });
}

// Lưu cập nhật class + teacher (dựa vào classId và teacherId cũ)
function saveClassTeacher() {
    crud.updateCustom({
        updateUrl: classConfig.api.updateBy2Id,
        inputMap: classConfig.inputMapUp2,
        keyFields: classConfig.keyFields, // Truyền mảng keyFields
        formId: classConfig.formId3,
        reload: loadClassIsTeacherTable
    });
}


function deleteClassName(id) {
    crud.delete({
        apiDeleteUrl: classConfig.api.deleteClassName,
        keyField: classConfig.keyField,
        id,
        reload: loadClassTable
    });
}

function deleteClassTeacher(record) {
    const id = {
        classId: record.classId,
        teacherId: record.teacherId
    };
    crud.deleteCustom({
        apiDeleteUrl: classConfig.api.deleteBy2Id,
        keyFields: classConfig.keyFields,
        id: id,
        reload: loadClassIsTeacherTable
    });
}
