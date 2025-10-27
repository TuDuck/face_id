const scheduleConfig = {
    inputMap: {
        scheduleId: 'scheduleId',
        courseId: 'courseId',
        courseName: 'courseName',
        classId: 'classId',
        lessonDate: 'lessonDate',
        startTime: 'startTime',
        endTime: 'endTime'
    },
    inputMapup: {
        scheduleId: 'upscheduleId',
        courseId: 'upcourseId',
        courseName: 'upcourseName',
        classId: 'upclassId',
        lessonDate: 'uplessonDate',
        startTime: 'upstartTime',
        endTime: 'upendTime'
    },
    formId: 'addScheduleForm',
    formId2: 'updateScheduleForm',
    keyField: 'scheduleId',
    keyFields: ['scheduleId', 'classId'],
    api: {
        get: 'http://localhost:8080/api/schedule/getSchedules',
        find: 'http://localhost:8080/api/schedule/findById?scheduleId=',
        insert: 'http://localhost:8080/api/schedule/addSchedule',
        update: 'http://localhost:8080/api/schedule/update',
        delete: 'http://localhost:8080/api/schedule'
    }
};
$(document).ready(function () {
    loadScheduleTable2();
});

function loadScheduleTable2() {
    const teacherId = localStorage.getItem('teacherId');
    console.log(teacherId+ "từ token")
    const apiWithParam = `${scheduleConfig.api.get}?teacherId=${encodeURIComponent(teacherId)}`;

    crud.loadTable({
        apiUrl: apiWithParam,
        tableSelector: '.data-table-schedule',
        columns: ['scheduleId','courseId','courseName','classId','lessonDate','startTime','endTime'],
        keyField: scheduleConfig.keyField,
        config: {
            editHandler: editSchedule,
            deleteHandler: deleteSchedule
        }
    });
}


function editSchedule(id) {
    crud.edit({
        apiFindUrl: scheduleConfig.api.find,
        id,
        inputMap: scheduleConfig.inputMapup,
        keyField: scheduleConfig.keyField,
        formId: scheduleConfig.formId2,
        saveHandler: saveSchedule
    });
}


function saveSchedule() {

     // Xác định hành động dựa trên trạng thái hoặc API
     const isUpdate = document.getElementById(scheduleConfig.formId2).classList.contains("show");
    
     // Chọn formId dựa trên hành động
     const formId = isUpdate ? scheduleConfig.formId2 : scheduleConfig.formId;
     const inputMap = isUpdate ? scheduleConfig.inputMapup : scheduleConfig.inputMap;
     

    crud.save({
        insertUrl: scheduleConfig.api.insert,
        updateUrl: scheduleConfig.api.update,
        inputMap: inputMap,
        keyField: scheduleConfig.keyField,
        formId: formId,
        reload: loadScheduleTable2
    });
}

function deleteSchedule(id) {
    crud.delete({
        apiDeleteUrl: scheduleConfig.api.delete,
        keyField: scheduleConfig.keyField,
        id,
        reload: loadScheduleTable2
    });
}