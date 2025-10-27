// localStorage.setItem('token', 'eyJhbGciOiJIUzI1NiJ9.eyJ0ZWFjaGVySWQiOiJhZG1pbiIsInJvbGVzIjpbIlJPTEVfQURNSU4iXSwic3ViIjoiYWRtaW4iLCJpYXQiOjE3NDY5Mzg4NjZ9.LwiVixPpsZV2ZoMfl_AT4WNX8d-QvL8n4LYJIIzdkUQ');
//  TODO backup nút sửa
// <button class="item" title="Edit" onclick='${config.editHandler.name}(${JSON.stringify(row)})'><i class="zmdi zmdi-edit"></i></button>
const crud = {
    token: () => localStorage.getItem('token'),

    loadTable({ apiUrl, tableSelector, columns, keyField, config }) {
        fetch(apiUrl, {
            method: 'GET',
            headers: {
                'Authorization': 'Bearer ' + crud.token(),
                'Content-Type': 'application/json'
            }
        })
        .then(res => res.json())
        .then(data => {
            const rows = Array.isArray(data?.content) ? data.content : Array.isArray(data) ? data : [];
            let html = '';
    
            if (rows.length === 0) {
                html = `<tr><td colspan="${columns.length + 2}" style="text-align: center;">Không có dữ liệu</td></tr>`;
            } else {
                rows.forEach(row => {
                    html += '<tr class="tr-shadow">';
                    html += `<td><label class="au-checkbox"><input type="checkbox"><span class="au-checkmark"></span></label></td>`;
                    columns.forEach(col => {
                        html += `<td>${row[col] ?? ''}</td>`;
                    });
    
                    // Xử lý nút "Sửa" và "Xóa"
                    let editParams;
                    if (config.keyFields && Array.isArray(config.keyFields)) {
                        // Truyền object chứa nhiều trường
                        const keyValues = {};
                        config.keyFields.forEach(field => {
                            keyValues[field] = row[field] ?? '';
                        });
                        editParams = JSON.stringify(keyValues).replace(/"/g, '&quot;'); // Thoát ký tự để dùng trong HTML
                    } else {
                        // Truyền một id (giữ logic cũ)
                        editParams = `'${row[keyField]}'`;
                    }
    
                    html += `
                    <td>
                        <div class="table-data-feature option-table">
                            <button class="item" title="Edit" onclick="${config.editHandler.name}(${editParams})"><i class="zmdi zmdi-edit"></i></button>
                            <button class="item" title="Delete" onclick="${config.deleteHandler.name}(${editParams})"><i class="zmdi zmdi-delete"></i></button>
                        </div>
                    </td>
                    </tr>
                    <tr class="spacer"></tr>`;
                });
            }
            console.log(config.editHandler.name);
            document.querySelector(tableSelector).innerHTML = html;
        })
        .catch(err => console.error(`❌ Lỗi khi tải bảng: ${err.message}`));
    }

    // loadTable({ apiUrl, tableSelector, columns, keyField, config }) { // trường hợp phân trang / không phân trang
    //     fetch(apiUrl, {
    //         method: 'GET',
    //         headers: {
    //             'Authorization': 'Bearer ' + crud.token(),
    //             'Content-Type': 'application/json'
    //         }
    //     })
    //     .then(res => res.json())
    //     .then(data => {
    //         const rows = Array.isArray(data?.content) ? data.content : Array.isArray(data) ? data : [];
    
    //         let html = '';
    
    //         if (rows.length === 0) {
    //             html = `<tr><td colspan="${columns.length + 2}" style="text-align: center;">Không có dữ liệu</td></tr>`;
    //         } else {
    //             rows.forEach(row => {
    //                 html += '<tr class="tr-shadow">';
    //                 html += `<td><label class="au-checkbox"><input type="checkbox"><span class="au-checkmark"></span></label></td>`;
    
    //                 columns.forEach(col => {
    //                     html += `<td>${row[col] ?? ''}</td>`;
    //                 });
    
    //                 const id = row[keyField];
    //                 html += `
    //                 <td>
    //                     <div class="table-data-feature option-table">
    //                         <button class="item" title="Edit" onclick="${config.editHandler.name}('${id}')"><i class="zmdi zmdi-edit"></i></button>
    //                         <button class="item" title="Delete" onclick="${config.deleteHandler.name}('${id}')"><i class="zmdi zmdi-delete"></i></button>
    //                     </div>
    //                 </td>
    //                 </tr>
    //                 <tr class="spacer"></tr>`;
    //             });
    //         }
    //         console.log(config.editHandler.name);
    //         document.querySelector(tableSelector).innerHTML = html;
    //     })
    //     .catch(err => console.error(`❌ Lỗi khi tải bảng: ${err.message}`));
    // }
    ,

    /// EDIT CUSTOM
    updateCustom({ updateUrl, inputMap, keyFields, formId, reload }) {
        const data = {};
        let fileInputId = null;
        let fileToRead = null;
    
        // Lấy dữ liệu từ form
        for (const [field, inputId] of Object.entries(inputMap)) {
            const el = document.getElementById(inputId);
            if (!el) return alert(`Không tìm thấy input: ${inputId}`);
    
            if (el.type === 'file') {
                if (el.files && el.files[0]) {
                    fileToRead = el.files[0];
                    fileInputId = field;
                } else data[field] = null;
            } else {
                const value = el.value.trim();
                if (!value) return alert(`⚠️ Trường "${field}" không được trống`);
                data[field] = value;
            }
        }
    
        // Tạo query parameters từ keyFields
        const queryParams = [];
        if (Array.isArray(keyFields)) {
            for (const field of keyFields) {
                const inputId = inputMap[field];
                const value = document.getElementById(inputId)?.value.trim();
                if (!value) return alert(`❌ Thiếu thông tin ${field}`);
                queryParams.push(`${encodeURIComponent(field)}=${encodeURIComponent(value)}`);
            }
        } else {
            // Hỗ trợ trường hợp chỉ có một keyField (giữ tương thích)
            const inputId = inputMap[keyFields];
            const value = document.getElementById(inputId)?.value.trim();
            if (!value) return alert(`❌ Thiếu thông tin ${keyFields}`);
            queryParams.push(`${encodeURIComponent(keyFields)}=${encodeURIComponent(value)}`);
        }
    
        // Tạo URL với query parameters
        const url = `${updateUrl}?${queryParams.join('&')}`;
    
        const send = (base64 = null) => {
            if (fileInputId) data[fileInputId] = base64 || null;
    
            fetch(url, {
                method: 'PUT',
                headers: {
                    'Authorization': 'Bearer ' + crud.token(),
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(data)
            })
            .then(res => res.json())
            .then(() => {
                alert("✅ Cập nhật thành công!");
                document.getElementById(formId).classList.remove("show");
                for (const inputId of Object.values(inputMap)) {
                    const el = document.getElementById(inputId);
                    if (el) el.value = "";
                }
                if (typeof reload === 'function') reload();
            })
            .catch(err => alert(`❌ Lỗi khi cập nhật: ${err.message}`));
        };
    
        if (fileToRead) {
            const reader = new FileReader();
            reader.onload = () => send(reader.result.split(',')[1]);
            reader.onerror = () => send();
            reader.readAsDataURL(fileToRead);
        } else {
            send();
        }
    }
    ,
    editCustom({ apiFindUrl, inputMap, keyField, formId, saveHandler }) {
        fetch(apiFindUrl, {
            headers: {
                'Authorization': 'Bearer ' + crud.token(),
                'Content-Type': 'application/json'
            }
        })
        .then(res => res.json())
        .then(data => {
            for (const [field, inputId] of Object.entries(inputMap)) {
                const el = document.getElementById(inputId);
                if (!el) continue;
                if (field === 'password') {
                    el.value = null;
                } else if (el.type !== 'file' && field in data) {
                    el.value = data[field];
                }
            }
            console.log(data)
            console.log(formId)
            console.log(inputMap)
            if (keyField && inputMap[keyField]) {
                document.getElementById(inputMap[keyField]).setAttribute("readonly", true);
            }
    
            document.getElementById(formId).classList.add("show");
            document.getElementById("saveBtn").setAttribute("onclick", `${saveHandler.name}()`);
            document.getElementById("updateBtn").setAttribute("onclick", `${saveHandler.name}()`);
        })
        .catch(err => alert("❌ Lỗi khi load dữ liệu: " + err.message));
    },
    
    /// EDIT (dùng chung)
    edit({ apiFindUrl, id, inputMap, keyField, formId, saveHandler }) {
        fetch(`${apiFindUrl}${id}`, {
            headers: {
                'Authorization': 'Bearer ' + crud.token(),
                'Content-Type': 'application/json'
            }
        })
        .then(res => res.json())
        .then(data => {
            for (const [field, inputId] of Object.entries(inputMap)) {
                console.log(field+":"+inputId)
                const el = document.getElementById(inputId);
                console.log(el);
                if (field == 'password') {
                    el.value = null;
                    continue;
                }
                if (el && field in data && el.type !== 'file') el.value = data[field];
            }
            if (keyField && inputMap[keyField]) {
                document.getElementById(inputMap[keyField]).setAttribute("readonly", true);
            }
            document.getElementById(formId).classList.add("show");
            console.log(formId)
            document.getElementById("saveBtn").setAttribute("onclick", `${saveHandler.name}()`);
            document.getElementById("updateBtn").setAttribute("onclick", `${saveHandler.name}()`);        })
        .catch(err => alert("❌ Lỗi khi load dữ liệu: " + err.message));
    },

    /// INSERT / UPDATE
    save({ insertUrl, updateUrl, inputMap, keyField, formId, reload }) {
        const data = {};
        let fileInputId = null;
        let fileToRead = null;

        for (const [field, inputId] of Object.entries(inputMap)) {
            const el = document.getElementById(inputId);
            if (!el) return alert(`Không tìm thấy input: ${inputId}`);

            // Kiểm tra nếu là trường password thì bỏ qua việc kiểm tra trống
            if (field == 'password' && el.value.trim() == "") {
            continue; // bỏ qua trường hợp password trống
            }

            if (el.type === 'file') {
                if (el.files && el.files[0]) {
                    fileToRead = el.files[0];
                    fileInputId = field;
                } else data[field] = null;
            } else {
                const value = el.value.trim();
                // Nếu để trống và là trường teacherId trong form addClassForm thì bỏ qua
                if (!value) {
                    // Trường hợp đặc biệt: bỏ qua teacherId nếu đang trong form addClassForm và teacherId thực sự rỗng
                    if (formId === 'addClassForm' && field === 'teacherId' && (value === '' || value === null)) {
                        continue; // Không thêm field này vào data
                    }

                    if (formId === 'addScheduleForm' && field === 'scheduleId' && (value === '' || value === null)) {
                        continue; // Không thêm field này vào data
                    }
                
                    // Các trường khác thì vẫn bắt buộc
                    return alert(`⚠️ Trường "${field}" không được trống`);
                }
                
                // Nếu có giá trị thì thêm như bình thường
                data[field] = value;
            }
            
        }
        console.log(data)

        const send = (base64 = null) => {
            if (fileInputId) data[fileInputId] = base64 || null;
            const isUpdate = document.getElementById(inputMap[keyField]).hasAttribute("readonly");
            const url = isUpdate ? updateUrl : insertUrl;
            const method = isUpdate ? 'PUT' : 'POST';

            fetch(url, {
                method,
                headers: {
                    'Authorization': 'Bearer ' + crud.token(),
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(data)
            })
            .then(res => res.json())
            .then(() => {
                alert(`✅ ${isUpdate ? 'Cập nhật' : 'Thêm'} thành công`);
                document.getElementById(formId).classList.remove("show");
                for (const inputId of Object.values(inputMap)) document.getElementById(inputId).value = "";
                if (reload) reload();
            })
            .catch(err => alert(`❌ Lỗi: ${err.message}`));
        };

        if (fileToRead) {
            const reader = new FileReader();
            reader.onload = () => send(reader.result.split(',')[1]);
            reader.onerror = () => send();
            reader.readAsDataURL(fileToRead);
        } else {
            send();
        }
    },

    /// DELETE
    delete({ apiDeleteUrl,keyField, id, reload }) {
        if (!confirm(`❓ Xoá ID: ${id}?`)) return;
    
        const url = `${apiDeleteUrl}?${keyField}=${encodeURIComponent(id)}`;
    
        fetch(url, {
            method: 'DELETE',
            headers: {
                'Authorization': 'Bearer ' + crud.token(),
                'Content-Type': 'application/json'
            }
        })
        .then(res => {
            if (!res.ok) throw new Error(`Xoá thất bại (status ${res.status})`);
            return res.text();
        })
        .then(() => {
            alert("🗑️ Xoá thành công!");
            if (reload) reload();
        })
        .catch(err => alert(`❌ Lỗi khi xoá: ${err.message}`));
    },

//// deleteCustom
deleteCustom({ apiDeleteUrl, customUrl, keyFields, id, reload }) {
    let url = customUrl;

    if (!url) {
        // Tạo URL từ keyFields
        const queryParams = [];
        if (Array.isArray(keyFields)) {
            for (const [field, value] of Object.entries(id)) {
                if (keyFields.includes(field)) {
                    queryParams.push(`${encodeURIComponent(field)}=${encodeURIComponent(value)}`);
                }
            }
        } else {
            // Hỗ trợ trường hợp chỉ có một keyField
            queryParams.push(`${encodeURIComponent(keyFields)}=${encodeURIComponent(id)}`);
        }
        url = `${apiDeleteUrl}?${queryParams.join('&')}`;
    }

    if (!confirm(`❓ Xoá bản ghi: ${JSON.stringify(id || url)}?`)) return;

    fetch(url, {
        method: 'DELETE',
        headers: {
            'Authorization': 'Bearer ' + crud.token(),
            'Content-Type': 'application/json'
        }
    })
    .then(res => {
        if (!res.ok) throw new Error(`Xoá thất bại (status ${res.status})`);
        return res.text();
    })
    .then(() => {
        alert("🗑️ Xoá thành công!");
        if (typeof reload === 'function') reload();
    })
    .catch(err => {
        alert(`❌ Lỗi khi xoá: ${err.message}`);
    });
},

/// khởi tạo điểm danh đặc thù 
generate({ url, reload }) {
    fetch(url, {
        method: 'POST',
        headers: {
            'Authorization': 'Bearer ' + crud.token(),
            'Content-Type': 'application/json'
        }
    })
    .then(res => {
        if (!res.ok) throw new Error('Tạo dữ liệu thất bại');
        alert('✅ Đã Làm mới dữ liệu!');
        if (typeof reload === 'function') reload();
    })
    .catch(err => {
        console.error(err);
        alert('❌ thất bại!');
    });
}
,

/// xuất excel
exportExcel({ url, inputMap, formId, fileName = "export.xlsx" }) {
    const params = {};
    for (const [key, inputId] of Object.entries(inputMap)) {
        const val = document.getElementById(inputId)?.value?.trim();
        console.log(key+":"+val)
        if (val) params[key] = val;
    }

    const query = new URLSearchParams(params).toString();
    const fullUrl = `${url}?${query}`;

    fetch(fullUrl, {
        method: 'GET',
        headers: {
            'Authorization': 'Bearer ' + crud.token()
        }
    })
    .then(res => {
        if (!res.ok) throw new Error("❌ Lỗi xuất file!");
        return res.blob();
    })
    .then(blob => {
        const fileURL = window.URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = fileURL;
        a.download = fileName;
        document.body.appendChild(a);
        a.click();
        a.remove();
    })
    .catch(err => {
        console.error(err);
        alert("❌ Không thể xuất Excel");
    });
}

};
