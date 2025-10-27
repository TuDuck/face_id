const attendanceConfig = {
    inputMap: {
        classId: 'classId',
        courseId: 'courseId',
        courseName: 'courseName',
        fromDate: 'fromDate',
        toDate: 'toDate',
    },
    formId: 'excelForm',
    columns: ['attendanceId','studentId','fullName','classId','courseId','courseName','sessionDate','startTime','checkinTime','status','note'],
    keyField: 'attendanceId',
    api: {
        get: 'http://localhost:8080/api/attendance/paged',
        insert: 'http://localhost:8080/api/attendance/generate-absent',
        excel: 'http://localhost:8080/api/attendance/export'
    }
};

$(document).ready(function () {
    loadAttendanceTable();
});


function loadAttendanceTable() {
    crud.loadTable({
        apiUrl: attendanceConfig.api.get,
        tableSelector: '.data-table-attendance',
        columns: attendanceConfig.columns,
        keyField: attendanceConfig.keyField,
        config: {
            editHandler: generateAttendance,
            deleteHandler: exportAttendanceExcel
        }
    });
}

function generateAttendance() {
    crud.generate({
        url: attendanceConfig.api.insert,
        reload: loadAttendanceTable
    });
}

function exportAttendanceExcel() {
    const getVal = id => document.getElementById(id)?.value?.trim() || '';
    const { classId, courseId, toDate } = attendanceConfig.inputMap;

    const classVal = getVal(classId);
    const courseVal = getVal(courseId);
    const dateVal = getVal(toDate);

    const fileName = `${classVal}_${courseVal}_${dateVal}.xlsx`;

    crud.exportExcel({
        url: attendanceConfig.api.excel,
        inputMap: attendanceConfig.inputMap,
        formId: attendanceConfig.formId,
        fileName
    });
}



