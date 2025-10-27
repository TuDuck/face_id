// localStorage.setItem('token', 'eyJhbGciOiJIUzI1NiJ9.eyJ0ZWFjaGVySWQiOiJhZG1pbiIsInJvbGVzIjpbIlJPTEVfQURNSU4iXSwic3ViIjoiYWRtaW4iLCJpYXQiOjE3NDY3MTMyNjF9.wqdxjRyNThKZdZYvjYJHF2mRiNDy6jPa4IANgibSX9I');

// //// table sinh vien
// $(document).ready(function () {
//     loadTableData(
//         'http://localhost:8080/api/student/getStudent',
//         '.data-table-student1',
//         ['studentId', 'fullName', 'classId']
//     );
// });

// function addStudentHandler() {
//     onAddItem(
//         'http://localhost:8080/api/student/create',
//         {
//             studentId: 'studentId',
//             fullName: 'fullName',
//             classId: 'classId',
//             imageBase64: 'imageBase64'
//         }
//     );
// }

// $(document).ready(loadTableData(
//     'http://localhost:8080/api/student/getStudent',
//     '.data-table-student',
//     ['studentId', 'fullName', 'classId'],
//     'studentId',
//     {
//         apiFindUrl: 'http://localhost:8080/api/student/findByStudentId?studentId=',
//         apiDeleteUrl: 'http://localhost:8080/api/student/delete/',
//         inputMap: {
//             studentId: 'studentId',
//             fullName: 'fullName',
//             classId: 'classId',
//             imageBase64: 'imageBase64'
//         },
//         saveHandler: saveStudent
//     }
// )
// );

// function saveStudent() {
//     addOrUpdateHandler(
//         'http://localhost:8080/api/student/create',
//         'http://localhost:8080/api/student/update',
//         {
//             studentId: 'studentId',
//             fullName: 'fullName',
//             classId: 'classId',
//             imageBase64: 'imageBase64'
//         },
//         'studentId'
//     );
// }


// function editStudentHandler(studentId) {
//     editHandler({
//         apiFindUrl: 'http://localhost:8080/api/student/findByStudentId?studentId=',
//         id: studentId,
//         keyField: 'studentId',
//         inputMap: {
//             studentId: 'studentId',
//             fullName: 'fullName',
//             classId: 'classId',
//             imageBase64: 'imageBase64'
//         },
//         formId: 'updateStudentForm',
//         saveHandler: saveStudent
//     });
// }



// //// table giáo viên
// $(document).ready(function () {
//     loadTableData(
//         'http://localhost:8080/auth/getTeacher',
//         '.data-table-teacher',
//         ['teacherId', 'fullName']
//     );
// });
// ///// table lớp
// $(document).ready(function () {
//     loadTableData(
//         'http://localhost:8080/api/student/getStudent',
//         '.data-table-class',
//         ['teacherId', 'fullName']
//     );
// });

// // //// table data fetch
// // function loadTableData(apiUrl, tableSelector, columns) {
// //     const token = localStorage.getItem('token');

// //     fetch(apiUrl, {
// //         method: 'GET',
// //         headers: {
// //             'Authorization': 'Bearer ' + token,
// //             'Content-Type': 'application/json'
// //         }
// //     })
// //     .then(res => {
// //         if (!res.ok) throw new Error('Unauthorized hoặc Token sai');
// //         return res.json();
// //     })
// //     .then(data => {
// //         console.log(`📥 Dữ liệu từ ${apiUrl}:`, data);

// //         let html = '';
// //         data.forEach(row => {
// //             html += '<tr class="tr-shadow"><td><label class="au-checkbox"><input type="checkbox"><span class="au-checkmark"></span></label></td>';
// //             columns.forEach(col => {
// //                 html += `<td>${row[col] || ''}</td>`;
// //             });
// //             html += `
// //                 <td>
// //                     <div class="table-data-feature option-table">
// //                         <button class="item" id="updateForm" onclick="showUpdateForm()" title="Edit"><i class="zmdi zmdi-edit"></i></button>
// //                         <button class="item" title="Delete"><i class="zmdi zmdi-delete"></i></button>
// //                         <button class="item" title="More"><i class="zmdi zmdi-more"></i></button>
// //                     </div>
// //                 </td>
// //             </tr><tr class="spacer"></tr>`;
// //         });

// //         $(tableSelector).html(html);
// //     })
// //     .catch(error => {
// //         console.error(`❌ Lỗi khi gọi API ${apiUrl}:`, error);
// //         $(tableSelector).html('<tr><td colspan="100%">Không thể tải dữ liệu.</td></tr>');
// //     });
// // }


// /// fetch dynamic + edit + delete 
// function loadTableData(apiUrl, tableSelector, columns, keyField, editConfig) {
//     const token = localStorage.getItem('token');

//     fetch(apiUrl, {
//         method: 'GET',
//         headers: {
//             'Authorization': 'Bearer ' + token,
//             'Content-Type': 'application/json'
//         }
//     })
//     .then(res => {
//         if (!res.ok) throw new Error('Unauthorized hoặc Token sai');
//         return res.json();
//     })
//     .then(data => {
//         let html = '';
//         data.forEach(row => {
//             html += '<tr class="tr-shadow"><td><label class="au-checkbox"><input type="checkbox"><span class="au-checkmark"></span></label></td>';
            
//             columns.forEach(col => {
//                 html += `<td>${row[col] || ''}</td>`;
//             });

//             const rowId = row[keyField];

//             html += `
//                 <td>
//                     <div class="table-data-feature option-table">
//                         <button class="item" title="Edit"
//                             onclick="editHandler('${editConfig.apiFindUrl}', ${JSON.stringify(editConfig.inputMap)}, ${editConfig.saveHandler}, '${rowId}')">
//                             <i class="zmdi zmdi-edit"></i>
//                         </button>
//                         <button class="item" title="Delete"
//                             onclick="deleteHandler('${editConfig.apiDeleteUrl}', '${rowId}', () => loadTableData('${apiUrl}', '${tableSelector}', ${JSON.stringify(columns)}, '${keyField}', ${JSON.stringify(editConfig).replace(/"/g, '&quot;')}))">
//                             <i class="zmdi zmdi-delete"></i>
//                         </button>
//                     </div>
//                 </td>
//             </tr><tr class="spacer"></tr>`;
//         });

//         $(tableSelector).html(html);
//     })
//     .catch(error => {
//         console.error(`❌ Lỗi khi gọi API ${apiUrl}:`, error);
//         $(tableSelector).html('<tr><td colspan="100%">Không thể tải dữ liệu.</td></tr>');
//     });
// }
// //// edit 
// function editHandler({ apiFindUrl, id, inputMap, keyField, formId, saveHandler }) {
//     const token = localStorage.getItem('token');

//     fetch(`${apiFindUrl}${id}`, {
//         method: 'GET',
//         headers: {
//             'Authorization': 'Bearer ' + token,
//             'Accept': 'application/json',
//             'Content-Type': 'application/json'
//         }
//     })
//     .then(res => {
//         if (!res.ok) throw new Error(`Không tìm thấy dữ liệu với ID: ${id}`);
//         return res.json();
//     })
//     .then(data => {
//         // Fill dữ liệu vào form
//         for (const [field, inputId] of Object.entries(inputMap)) {
//             const input = document.getElementById(inputId);
//             if (!input || !(field in data)) continue;
//             if (input.type !== 'file') {
//                 input.value = data[field];
//             }
//         }

//         // Set readonly cho trường ID (keyField)
//         if (keyField && inputMap[keyField]) {
//             const idInput = document.getElementById(inputMap[keyField]);
//             if (idInput) idInput.setAttribute('readonly', true);
//         }

//         // Hiện form
//         document.getElementById(formId).classList.add("show");

//         // Gán lại nút lưu
//         const saveBtn = document.getElementById("saveStudentBtn");
//         if (saveBtn) saveBtn.setAttribute("onclick", `${saveHandler.name}()`);
//     })
//     .catch(err => alert("❌ Lỗi khi tải dữ liệu: " + err.message));
// }



// /// insert
// function onAddItem(apiUrl, inputMap, refreshFn) {
//     const token = localStorage.getItem('token');
//     const data = {};
//     let fileInputId = null;
//     let fileToRead = null;

//     // Lặp qua danh sách input
//     for (const [fieldName, inputId] of Object.entries(inputMap)) {
//         const inputEl = document.getElementById(inputId);
//         if (!inputEl) {
//             alert(`❌ Không tìm thấy input "${inputId}"`);
//             return;
//         }

//         // Nếu là input file
//         if (inputEl.type === 'file') {
//             if (inputEl.files && inputEl.files[0]) {
//                 fileInputId = fieldName;
//                 fileToRead = inputEl.files[0];
//             } else {
//                 data[fieldName] = null; // nếu không chọn ảnh
//             }
//         } else {
//             const value = inputEl.value.trim();
//             if (!value) {
//                 alert(`⚠️ Trường "${fieldName}" không được bỏ trống!`);
//                 return;
//             }
//             data[fieldName] = value;
//         }
//     }

//     const sendData = (base64Image = null) => {
//         if (fileInputId && base64Image) {
//             data[fileInputId] = base64Image;
//         }

//         fetch(apiUrl, {
//             method: 'POST',
//             headers: {
//                 'Authorization': 'Bearer ' + token,
//                 'Content-Type': 'application/json'
//             },
//             body: JSON.stringify(data)
//         })
//         .then(res => {
//             if (!res.ok) throw new Error(`Không thể thêm (status ${res.status})`);
//             return res.json();
//         })
//         .then(() => {
//             alert("✅ Thêm thành công!");
//             closeAddForm();
//             resetFormInputs(Object.values(inputMap));
//             if (typeof refreshFn === 'function') refreshFn();
//         })
//         .catch(error => {
//             console.error("❌ Lỗi khi thêm:", error);
//             alert("❌ Lỗi thêm: " + error.message);
//         });
//     };

//     // Nếu có ảnh → convert trước rồi gửi
//     if (fileToRead) {
//         const reader = new FileReader();
//         reader.onload = () => {
//             const base64 = reader.result.split(',')[1]; // loại bỏ header data:image
//             sendData(base64);
//         };
//         reader.onerror = () => {
//             alert("❌ Lỗi đọc file ảnh");
//             sendData(); // fallback
//         };
//         reader.readAsDataURL(fileToRead);
//     } else {
//         sendData();
//     }
// }

// function resetFormInputs(ids) {
//     ids.forEach(id => {
//         const input = document.getElementById(id);
//         if (input) input.value = "";
//     });
// }

